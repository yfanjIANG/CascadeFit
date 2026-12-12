#!/usr/bin/env python3
"""Stage 3: 100% offline grading, voting invariants, and FLOPs/Kinetics accounting."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cascade.accounting.flops import (
    DEFAULT_MODELS_CONFIG,
    FlopsMode,
    compute_group_flops,
    load_models_config,
)
from cascade.accounting.kinetics import dense_cost, load_architectures
from cascade.data.loaders import read_problems_jsonl
from cascade.eval.grader import HAVE_MATH_VERIFY, grade_solution
from cascade.eval.voting import build_sample_pools, paired_vote_and_oracle
from cascade.schemas import GenerationRecord, GradeRecord, RunMetadata, from_jsonl, to_jsonl


def _resolve_model_key(model_id: str, models_config_path: Path) -> str:
    models = load_models_config(models_config_path)["models"]
    for key, spec in models.items():
        if spec.get("model_id") == model_id:
            return str(key)
    raise ValueError(f"Could not map model_id {model_id!r} to a key in {models_config_path}")


def grade_run(
    run_dir: Path,
    *,
    data_dir: Path = Path("data"),
    models_config_path: Path = DEFAULT_MODELS_CONFIG,
    use_math_verify: bool = True,
    seed: int = 17,
) -> dict[str, Any]:
    """Grade one completed run directory offline and emit graded.jsonl + grade_summary.json."""
    meta_path = run_dir / "metadata.json"
    gen_path = run_dir / "generations.jsonl"
    if not meta_path.exists() or not gen_path.exists():
        raise FileNotFoundError(f"Run directory {run_dir} must contain metadata.json and generations.jsonl")

    metadata = RunMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    generations = from_jsonl(gen_path, GenerationRecord)
    if not generations:
        raise ValueError(f"{gen_path} contains zero GenerationRecord rows")

    data_file = data_dir / f"{metadata.dataset}.jsonl"
    if not data_file.exists():
        raise FileNotFoundError(f"Missing gold dataset file: {data_file}")
    gold_by_id = {
        str(row.get("question_id") or row["problem_id"]): row
        for row in read_problems_jsonl(data_file)
    }

    model_key = _resolve_model_key(metadata.model_id, models_config_path)
    architectures = load_architectures(models_config_path)
    arch = architectures[model_key]

    grade_records: list[GradeRecord] = []
    gens_by_q: dict[str, list[GenerationRecord]] = defaultdict(list)
    pool_rows: list[dict[str, Any]] = []

    for gen in generations:
        problem = gold_by_id.get(gen.question_id)
        if problem is None:
            raise KeyError(f"Question {gen.question_id!r} not found in {data_file}")
        gold = str(problem["answer"])
        res = grade_solution(
            gen.raw_text,
            gold,
            dataset=gen.dataset,
            finish_reason=gen.finish_reason,
            use_math_verify=use_math_verify,
        )
        grec = GradeRecord(
            question_id=gen.question_id,
            sample_idx=gen.sample_idx,
            pred=res.pred,
            gold=gold,
            extraction_method=res.extraction_method,
            grade_method=res.grade_method,
            is_truncated=res.is_truncated,
            extracted_correct=res.extracted_correct,
            strict_correct=res.strict_correct,
        )
        grade_records.append(grec)
        gens_by_q[gen.question_id].append(gen)
        pool_rows.append(
            {
                "model": model_key,
                "question_id": gen.question_id,
                "sample_idx": gen.sample_idx,
                "pred": grec.pred,
                "strict_correct": grec.strict_correct,
                "is_truncated": grec.is_truncated,
            }
        )

    to_jsonl(run_dir / "graded.jsonl", grade_records)

    # Validate uniform sample count per question
    sample_counts = {len(recs) for recs in gens_by_q.values()}
    k_samples = max(sample_counts)
    n_questions = len(gens_by_q)

    # Accounting per question
    flops_cached_list: list[float] = []
    flops_naive_list: list[float] = []
    kinetics_list: list[float] = []
    for qid, recs in sorted(gens_by_q.items()):
        ordered = sorted(recs, key=lambda r: r.sample_idx)
        flops_cached_list.append(
            compute_group_flops(
                model_key, ordered, mode=FlopsMode.PREFIX_CACHED, config_path=models_config_path
            )
        )
        flops_naive_list.append(
            compute_group_flops(
                model_key, ordered, mode=FlopsMode.NAIVE_NO_CACHE, config_path=models_config_path
            )
        )
        kinetics_list.append(
            dense_cost(
                arch,
                ordered[0].prompt_tokens,
                [r.completion_tokens for r in ordered],
            ).total_eflops
        )

    extraction_counts = Counter(r.extraction_method for r in grade_records)
    grade_counts = Counter(r.grade_method for r in grade_records)

    summary: dict[str, Any] = {
        "run_id": metadata.run_id,
        "dataset": metadata.dataset,
        "split": metadata.split,
        "model_key": model_key,
        "model_id": metadata.model_id,
        "math_verify_used": bool(use_math_verify and HAVE_MATH_VERIFY),
        "n_questions": n_questions,
        "k_samples": k_samples,
        "total_completions": len(grade_records),
        "strict_accuracy": float(np.mean([r.strict_correct for r in grade_records])),
        "extracted_accuracy": float(np.mean([r.extracted_correct for r in grade_records])),
        "truncation_rate": float(np.mean([r.is_truncated for r in grade_records])),
        "extraction_method_counts": dict(sorted(extraction_counts.items())),
        "grade_method_counts": dict(sorted(grade_counts.items())),
        "avg_prompt_tokens": float(np.mean([recs[0].prompt_tokens for recs in gens_by_q.values()])),
        "avg_completion_tokens": float(np.mean([g.completion_tokens for g in generations])),
        "avg_flops_prefix_cached": float(np.mean(flops_cached_list)),
        "avg_flops_naive": float(np.mean(flops_naive_list)),
        "avg_kinetics_eflops": float(np.mean(kinetics_list)),
    }

    if k_samples > 1:
        pools = build_sample_pools(pool_rows, use_math_verify=use_math_verify)
        rng = np.random.default_rng(seed)
        vote_scores: list[float] = []
        oracle_scores: list[float] = []
        for qid in sorted(gens_by_q):
            pool = pools[(model_key, qid)]
            n_avail = len(pool.cluster_ids)
            v_acc, o_acc = paired_vote_and_oracle(pool, n_avail, rng)
            vote_scores.append(v_acc)
            oracle_scores.append(o_acc)
        majority_vote_acc = float(np.mean(vote_scores))
        oracle_pass_acc = float(np.mean(oracle_scores))
        if majority_vote_acc > oracle_pass_acc + 1e-12:
            raise AssertionError(
                f"Invariant violated: majority_vote_acc ({majority_vote_acc}) > "
                f"oracle_pass_acc ({oracle_pass_acc})"
            )
        summary["majority_vote_acc"] = majority_vote_acc
        summary["oracle_pass_acc"] = oracle_pass_acc

    summary_path = run_dir / "grade_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-dir", nargs="+", type=Path, help="One or more run artifact directories")
    target.add_argument("--run-name", nargs="+", help="One or more run names under --runs-dir")

    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    parser.add_argument("--no-math-verify", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_dirs = (
        list(args.run_dir)
        if args.run_dir
        else [args.runs_dir / name for name in args.run_name]
    )
    for run_dir in run_dirs:
        summary = grade_run(
            run_dir,
            data_dir=args.data_dir,
            models_config_path=args.models_config,
            use_math_verify=not args.no_math_verify,
        )
        extra = ""
        if "majority_vote_acc" in summary:
            extra = (
                f"  maj@{summary['k_samples']}={100 * summary['majority_vote_acc']:.1f}%"
                f"  oracle={100 * summary['oracle_pass_acc']:.1f}%"
            )
        print(
            f"{summary['run_id']}: n={summary['n_questions']} k={summary['k_samples']} "
            f"strict_acc={100 * summary['strict_accuracy']:.1f}% "
            f"extracted_acc={100 * summary['extracted_accuracy']:.1f}% "
            f"trunc={100 * summary['truncation_rate']:.1f}%{extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
