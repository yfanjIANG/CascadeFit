#!/usr/bin/env python3
"""Stage 2: Execute declarative lossless logprob inference runs (vLLM or CPU mock)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cascade.accounting.flops import DEFAULT_MODELS_CONFIG
from cascade.data.loaders import DEFAULT_DATASETS_CONFIG, load_dataset_config, read_problems_jsonl
from cascade.inference.runner import (
    DEFAULT_INFERENCE_CONFIG,
    ResolvedRunConfig,
    load_inference_config,
    make_runner,
    resolve_run_config,
)


def _expected_split_size(dataset_name: str, datasets_cfg: dict[str, Any]) -> int | None:
    if dataset_name in datasets_cfg.get("calibration", {}):
        return int(datasets_cfg["calibration"][dataset_name]["sample_size"])
    if dataset_name in datasets_cfg.get("evaluation", {}):
        return int(datasets_cfg["evaluation"][dataset_name]["expected_size"])
    return None


def select_run_names(
    args: argparse.Namespace,
    inf_cfg: dict[str, Any],
) -> list[str]:
    runs = inf_cfg["runs"]
    if args.all:
        return list(runs.keys())
    if args.group:
        return [name for name, spec in runs.items() if spec.get("group") == args.group]
    if args.run_name:
        for name in args.run_name:
            if name not in runs:
                raise SystemExit(f"Unknown --run-name {name!r}; available: {sorted(runs)}")
        return list(args.run_name)
    raise SystemExit("Specify one of --run-name <name>, --group {greedy,sample4}, or --all.")


def run_cli(argv: list[str] | None = None) -> list[dict[str, Any]]:
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--run-name", nargs="+", help="One or more preset run names from configs/inference.yaml")
    selector.add_argument("--group", choices=["greedy", "sample4"], help="Select an entire run group")
    selector.add_argument("--all", action="store_true", help="Select all configured runs")

    parser.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    parser.add_argument("--inference-config", type=Path, default=DEFAULT_INFERENCE_CONFIG)
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--limit", type=int, default=None, help="Cap number of questions (smoke testing)")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate & print resolved runs without executing")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graphs in vLLM")
    parser.add_argument("--fail-after", type=int, default=None, help="Mock-only crash hook after N questions")
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    inf_cfg = load_inference_config(args.inference_config)
    datasets_cfg = load_dataset_config(args.datasets_config)
    valid_datasets = set(datasets_cfg["calibration"]) | set(datasets_cfg["evaluation"])

    selected_names = select_run_names(args, inf_cfg)
    resolved: list[ResolvedRunConfig] = []
    for name in selected_names:
        rcfg = resolve_run_config(
            name,
            inference_config_path=args.inference_config,
            models_config_path=args.models_config,
        )
        if rcfg.dataset not in valid_datasets:
            raise ValueError(f"Run {name!r} references unknown dataset {rcfg.dataset!r}")
        resolved.append(rcfg)

    if args.dry_run:
        print(f"DRY RUN — validated {len(resolved)} run(s):")
        print(
            f"{'run_name':<30} {'group':<8} {'model':<5} {'dataset':<16} "
            f"{'k':>2} {'T':>4} {'top_p':>5} {'lp_k':>4} {'conc':>4} {'est_q':>6} {'est_comp':>8}"
        )
        plan: list[dict[str, Any]] = []
        for rcfg in resolved:
            data_file = args.data_dir / f"{rcfg.dataset}.jsonl"
            if data_file.exists():
                n_q = len(read_problems_jsonl(data_file))
            else:
                n_q = _expected_split_size(rcfg.dataset, datasets_cfg) or 0
            if args.limit is not None:
                n_q = min(n_q, args.limit)
            est_comp = n_q * rcfg.k
            print(
                f"{rcfg.run_name:<30} {rcfg.group:<8} {rcfg.model_key:<5} {rcfg.dataset:<16} "
                f"{rcfg.k:>2} {rcfg.temperature:>4.1f} {rcfg.top_p:>5.2f} {rcfg.logprobs_k:>4} "
                f"{rcfg.serving_concurrency:>4} {n_q:>6} {est_comp:>8}"
            )
            plan.append(
                {
                    "run_name": rcfg.run_name,
                    "group": rcfg.group,
                    "model": rcfg.model_key,
                    "dataset": rcfg.dataset,
                    "k": rcfg.k,
                    "estimated_questions": n_q,
                    "estimated_completions": est_comp,
                }
            )
        return plan

    summaries: list[dict[str, Any]] = []
    for rcfg in resolved:
        data_file = args.data_dir / f"{rcfg.dataset}.jsonl"
        if not data_file.exists():
            raise SystemExit(f"Missing prepared dataset file: {data_file} (run scripts/01_prepare_data.py first)")
        questions = read_problems_jsonl(data_file)
        if args.limit is not None:
            questions = questions[: args.limit]
        run_dir = args.output_dir / rcfg.run_name
        runner = make_runner(
            args.backend,
            rcfg,
            run_dir,
            resume=args.resume,
            fail_after=args.fail_after,
            enforce_eager=args.enforce_eager,
        )
        summary = runner.run(questions)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False))
    return summaries


def main(argv: list[str] | None = None) -> int:
    run_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
