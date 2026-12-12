"""Realized-cost-aligned cascade evaluation, Paired Bootstrap, and difficulty diagnostics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..accounting.flops import DEFAULT_MODELS_CONFIG, FlopsMode, compute_group_flops
from ..accounting.kinetics import dense_cost, load_architectures
from ..accounting.serving import MEASURED_AXIS_TO_REGIME, ServingCostModel
from ..data.loaders import read_problems_jsonl
from ..eval.voting import build_sample_pools, subset_vote_correctness
from ..inference.logprobs import read_traces_gz
from ..schemas import GenerationRecord, GradeRecord, from_jsonl
from .baselines import CascadeDecisionResult, StaticFrontier, StaticPolicyPoint
from .features import recompute_window_features_from_traces
from .policy import ModelSplitData, SplitBundle
from .stats import paired_bootstrap_diff


def _load_single_greedy_run(
    run_dir: Path,
    model_key: str,
    *,
    models_config_path: Path,
    window_size: Optional[int] = None,
    serving_cost_model: Optional[ServingCostModel] = None,
) -> tuple[list[GenerationRecord], list[GradeRecord], dict[str, np.ndarray], Optional[dict[tuple[str, int], dict[str, float]]]]:
    gens = from_jsonl(run_dir / "generations.jsonl", GenerationRecord)
    grades = from_jsonl(run_dir / "graded.jsonl", GradeRecord)
    gen_by_q = {g.question_id: g for g in gens if g.sample_idx == 0}
    grade_by_q = {g.question_id: g for g in grades if g.sample_idx == 0}
    qids = sorted(set(gen_by_q) & set(grade_by_q))
    if not qids:
        raise ValueError(f"{run_dir}: no aligned greedy records found")

    ordered_gens = [gen_by_q[q] for q in qids]
    ordered_grades = [grade_by_q[q] for q in qids]

    arch = load_architectures(models_config_path)[model_key]
    flops_cached = np.array(
        [
            compute_group_flops(model_key, [g], mode=FlopsMode.PREFIX_CACHED, config_path=models_config_path)
            for g in ordered_gens
        ],
        dtype=np.float64,
    )
    kinetics = np.array(
        [dense_cost(arch, g.prompt_tokens, [g.completion_tokens]).total_eflops for g in ordered_gens],
        dtype=np.float64,
    )
    costs = {
        "flops_prefix_cached": flops_cached,
        "kinetics_eflops": kinetics,
    }
    if serving_cost_model is not None:
        avail = serving_cost_model.available_regimes()
        for axis_name, regime in MEASURED_AXIS_TO_REGIME.items():
            if regime in avail:
                costs[axis_name] = np.array(
                    [
                        serving_cost_model.question_usd(
                            model_key, g.completion_tokens, regime=regime, decode_mode="greedy"
                        )
                        for g in ordered_gens
                    ],
                    dtype=np.float64,
                )

    overrides = None
    traces_path = run_dir / "traces.jsonl.gz"
    if window_size is not None and traces_path.exists():
        overrides = recompute_window_features_from_traces(read_traces_gz(traces_path), window_size)
    return ordered_gens, ordered_grades, costs, overrides


def load_split_bundle(
    *,
    dataset: str,
    split_label: str,
    runs_dir: Path,
    data_dir: Path,
    models_config_path: Path = DEFAULT_MODELS_CONFIG,
    greedy_template: str = "greedy_{model_lower}_{split}",
    models: Sequence[str] = ("0.5B", "1.5B", "7B"),
    window_size: Optional[int] = None,
    serving_cost_model: Optional[ServingCostModel] = None,
) -> SplitBundle:
    """Load and align greedy outputs, grades, and multi-axis costs across models for one split."""
    data_file = data_dir / f"{dataset}.jsonl"
    problems_by_id = {
        str(row.get("question_id") or row["problem_id"]): row
        for row in read_problems_jsonl(data_file)
    }

    loaded: dict[str, tuple[dict[str, GenerationRecord], dict[str, GradeRecord], dict[str, dict[str, float]], Optional[dict[tuple[str, int], dict[str, float]]]]] = {}
    common_ids: Optional[set[str]] = None
    for m in models:
        run_name = greedy_template.format(model_lower=m.lower(), split=dataset)
        run_dir = runs_dir / run_name
        gens, grades, costs, ovr = _load_single_greedy_run(
            run_dir,
            m,
            models_config_path=models_config_path,
            window_size=window_size,
            serving_cost_model=serving_cost_model,
        )
        g_map = {g.question_id: g for g in gens}
        gr_map = {g.question_id: g for g in grades}
        c_map = {
            axis: {g.question_id: float(vals[idx]) for idx, g in enumerate(gens)}
            for axis, vals in costs.items()
        }
        loaded[m] = (g_map, gr_map, c_map, ovr)
        qset = set(g_map)
        common_ids = qset if common_ids is None else (common_ids & qset)

    assert common_ids is not None
    aligned_ids = sorted(common_ids)
    if not aligned_ids:
        raise ValueError(f"No common question_ids across models {models} for dataset {dataset!r}")

    difficulties: list[Optional[int]] = []
    for qid in aligned_ids:
        prob = problems_by_id.get(qid, {})
        diff = prob.get("difficulty") if prob.get("difficulty") is not None else prob.get("level")
        difficulties.append(int(diff) if diff is not None else None)

    model_data: dict[str, ModelSplitData] = {}
    for m in models:
        g_map, gr_map, c_map, ovr = loaded[m]
        aligned_gens = [g_map[qid] for qid in aligned_ids]
        aligned_grades = [gr_map[qid] for qid in aligned_ids]
        strict_ok = np.array([1.0 if gr.strict_correct else 0.0 for gr in aligned_grades], dtype=np.float64)
        aligned_costs = {
            axis: np.array([c_map[axis][qid] for qid in aligned_ids], dtype=np.float64)
            for axis in c_map
        }
        model_data[m] = ModelSplitData(
            model_key=m,
            generations=aligned_gens,
            grades=aligned_grades,
            strict_correct=strict_ok,
            costs=aligned_costs,
            window_overrides=ovr,
        )

    return SplitBundle(
        dataset=dataset,
        split=split_label,
        question_ids=aligned_ids,
        difficulties=difficulties,
        models=model_data,
    )


def load_sample_pool_for_bundle(
    *,
    bundle: SplitBundle,
    model_key: str,
    run_dir: Path,
    models_config_path: Path = DEFAULT_MODELS_CONFIG,
    use_math_verify: bool = True,
    serving_cost_model: Optional[ServingCostModel] = None,
) -> Optional[dict[str, Any]]:
    """Load multi-sample pool aligned to `bundle.question_ids`, returning max_votes, vote_acc, costs."""
    gen_path = run_dir / "generations.jsonl"
    grade_path = run_dir / "graded.jsonl"
    if not gen_path.exists() or not grade_path.exists():
        return None

    gens = from_jsonl(gen_path, GenerationRecord)
    grades = from_jsonl(grade_path, GradeRecord)
    gens_by_q: dict[str, list[GenerationRecord]] = defaultdict(list)
    for g in gens:
        gens_by_q[g.question_id].append(g)

    if not all(qid in gens_by_q for qid in bundle.question_ids):
        return None

    grade_map = {(g.question_id, g.sample_idx): g for g in grades}
    pool_rows: list[dict[str, Any]] = []
    for qid in bundle.question_ids:
        for g in sorted(gens_by_q[qid], key=lambda r: r.sample_idx):
            gr = grade_map[(g.question_id, g.sample_idx)]
            pool_rows.append(
                {
                    "model": model_key,
                    "question_id": qid,
                    "sample_idx": g.sample_idx,
                    "pred": gr.pred,
                    "strict_correct": gr.strict_correct,
                    "is_truncated": gr.is_truncated,
                }
            )
    pools = build_sample_pools(pool_rows, use_math_verify=use_math_verify)
    arch = load_architectures(models_config_path)[model_key]

    k = len(gens_by_q[bundle.question_ids[0]])
    max_votes = np.zeros(len(bundle.question_ids), dtype=int)
    vote_acc = np.zeros(len(bundle.question_ids), dtype=np.float64)
    flops_cached = np.zeros(len(bundle.question_ids), dtype=np.float64)
    kinetics = np.zeros(len(bundle.question_ids), dtype=np.float64)
    measured_costs: dict[str, np.ndarray] = {}
    if serving_cost_model is not None:
        avail = serving_cost_model.available_regimes()
        for axis_name, regime in MEASURED_AXIS_TO_REGIME.items():
            if regime in avail:
                measured_costs[axis_name] = np.zeros(len(bundle.question_ids), dtype=np.float64)

    for idx, qid in enumerate(bundle.question_ids):
        pool = pools[(model_key, qid)]
        valid = pool.cluster_ids[pool.cluster_ids >= 0]
        if len(valid) > 0:
            _, counts = np.unique(valid, return_counts=True)
            max_votes[idx] = int(counts.max())
        vote_acc[idx] = subset_vote_correctness(pool, np.arange(len(pool.cluster_ids), dtype=int))
        ordered = sorted(gens_by_q[qid], key=lambda r: r.sample_idx)
        gen_lens = [r.completion_tokens for r in ordered]
        flops_cached[idx] = compute_group_flops(
            model_key, ordered, mode=FlopsMode.PREFIX_CACHED, config_path=models_config_path
        )
        kinetics[idx] = dense_cost(
            arch, ordered[0].prompt_tokens, gen_lens
        ).total_eflops
        if serving_cost_model is not None:
            for axis_name, arr in measured_costs.items():
                regime = MEASURED_AXIS_TO_REGIME[axis_name]
                # Fall back to greedy rate if sample4 cell wasn't separately measured in that regime
                try:
                    arr[idx] = serving_cost_model.question_usd(
                        model_key, gen_lens, regime=regime, decode_mode=f"sample{k}"
                    )
                except KeyError:
                    arr[idx] = serving_cost_model.question_usd(
                        model_key, gen_lens, regime=regime, decode_mode="greedy"
                    )

    return {
        "model_key": model_key,
        "k": k,
        "max_votes": max_votes,
        "vote_acc": vote_acc,
        "costs": {
            "flops_prefix_cached": flops_cached,
            "kinetics_eflops": kinetics,
            **measured_costs,
        },
    }


def build_static_frontier_for_bundle(
    bundle: SplitBundle,
    axis: str,
    sample_pools: Optional[dict[str, dict[str, Any]]] = None,
) -> StaticFrontier:
    """Build B0 upper concave hull from all static greedy + sample@k policies on `axis`.

    For `measured_usd_colocated`, static single-model policies run exclusively without VRAM
    co-location, so B0 uses `bundle.reference_cost_axis(axis)` (`measured_usd_two_stage`)
    normalized by exclusive `7B` USD.
    """
    ref_axis = bundle.reference_cost_axis(axis)
    unit = bundle.cost_unit(axis)
    points: list[StaticPolicyPoint] = []
    for m_key, md in bundle.models.items():
        points.append(
            StaticPolicyPoint(
                name=f"{m_key} greedy",
                per_q_cost=md.costs[ref_axis] / unit,
                per_q_acc=md.strict_correct,
            )
        )
    if sample_pools:
        for label, pool_info in sample_pools.items():
            if pool_info is None:
                continue
            pool_axis = ref_axis if ref_axis in pool_info["costs"] else axis
            points.append(
                StaticPolicyPoint(
                    name=f"{pool_info['model_key']} vote@{pool_info['k']}",
                    per_q_cost=pool_info["costs"][pool_axis] / unit,
                    per_q_acc=pool_info["vote_acc"],
                )
            )
    return StaticFrontier(points)


def evaluate_decision(
    decision: CascadeDecisionResult,
    eval_bundle: SplitBundle,
    *,
    axis: str,
    static_frontier: StaticFrontier,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a routing decision against the static frontier at its REALIZED eval cost.

    Anti-cheating invariant: always queries `static_frontier` at `realized_cost_x`
    (never at `target_budget_x`) before computing Paired Bootstrap CIs.
    """
    unit = eval_bundle.cost_unit(axis)
    realized_cost_x = float(np.mean(decision.per_q_cost) / unit)
    realized_acc = float(np.mean(decision.per_q_acc))
    escalation_rate = float(np.mean(decision.escalation_prob))

    left_v, right_v, weight_r = static_frontier.mixture_at(realized_cost_x)
    static_acc_at_realized = static_frontier.accuracy_at(realized_cost_x)
    static_per_q_acc = static_frontier.per_question_accuracy_at(realized_cost_x)

    boot = paired_bootstrap_diff(
        decision.per_q_acc,
        static_per_q_acc,
        n_boot=n_boot,
        seed=seed,
    )

    result: dict[str, Any] = {
        "dataset": eval_bundle.dataset,
        "axis": axis,
        "method": decision.method,
        "target_budget_x": float(decision.target_budget_x),
        "feasible": bool(decision.feasible),
        "n_questions": len(eval_bundle.question_ids),
        "realized_cost_x": realized_cost_x,
        "budget_error_x": realized_cost_x - float(decision.target_budget_x),
        "realized_acc": realized_acc,
        "escalation_rate": escalation_rate,
        "static_frontier_acc_at_realized_cost": static_acc_at_realized,
        "static_frontier_mixture": {
            "left": left_v.name,
            "right": right_v.name,
            "weight_right": float(weight_r),
        },
        "delta_pp": boot["delta_pp"],
        "ci95_low_pp": boot["ci95_low_pp"],
        "ci95_high_pp": boot["ci95_high_pp"],
        "significant_positive": boot["significant_positive"],
        "stage_details": decision.stage_details,
    }

    # Difficulty-level diagnostic breakdown (e.g. MATH-500 L1..L5)
    diffs = eval_bundle.difficulties
    if any(lv is not None for lv in diffs):
        first_model = str(decision.stage_details.get("first_stage_model", "1.5B"))
        if first_model not in eval_bundle.models:
            first_model = "1.5B"
        y_first = eval_bundle.models[first_model].strict_correct
        y_7b = eval_bundle.models["7B"].strict_correct
        c_7b_x = eval_bundle.models["7B"].costs[axis] / unit

        levels_arr = np.array([-1 if d is None else int(d) for d in diffs])
        by_level: dict[str, dict[str, Any]] = {}
        for lv in sorted(lv for lv in set(levels_arr.tolist()) if lv >= 0):
            mask = levels_arr == lv
            esc_lv = decision.escalation_prob[mask]
            wrong_first = (1.0 - y_first[mask])
            denom_wrong = float(np.sum(wrong_first))
            # Fraction of first-stage errors on this level rescued by 7B under this policy
            rescued_by_policy = float(np.sum(esc_lv * wrong_first * y_7b[mask]))
            rescue_rate = (rescued_by_policy / denom_wrong) if denom_wrong > 0 else 0.0
            # Conditional 7B rescue rate among escalated wrong first-stage questions
            esc_wrong_denom = float(np.sum(esc_lv * wrong_first))
            cond_rescue_rate = (rescued_by_policy / esc_wrong_denom) if esc_wrong_denom > 0 else 0.0

            by_level[f"L{lv}"] = {
                "n": int(np.sum(mask)),
                "escalation_rate": float(np.mean(esc_lv)),
                "policy_acc": float(np.mean(decision.per_q_acc[mask])),
                "static_acc_at_realized_cost": float(np.mean(static_per_q_acc[mask])),
                "delta_pp": 100.0 * float(np.mean(decision.per_q_acc[mask] - static_per_q_acc[mask])),
                "rescue_rate": rescue_rate,
                "conditional_rescue_rate": cond_rescue_rate,
                "mean_7b_cost_x": float(np.mean(c_7b_x[mask])),
            }
        result["by_difficulty"] = by_level

    return result
