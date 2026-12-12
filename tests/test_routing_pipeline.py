"""Zero-leakage calibration, frontier, oracle, cost-aware advantage, and E2E routing tests."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cascade.inference.logprobs import TokenSignal, make_trace_record
from cascade.routing.baselines import (
    CascadeDecisionResult,
    OracleCascade,
    StaticFrontier,
    StaticPolicyPoint,
)
from cascade.routing.evaluator import evaluate_decision
from cascade.routing.features import recompute_window_features_from_traces
from cascade.routing.policy import (
    CostAware2TierPolicy,
    CostAware3TierPolicy,
    LocalUncertaintyPolicy,
    ModelSplitData,
    NaiveNLLPolicy,
    RescuabilityPolicy,
    SplitBundle,
)
from cascade.schemas import GenerationRecord, GradeRecord, LogprobStats

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_bundle(
    n: int,
    *,
    seed: int,
    dataset: str = "math_syn",
    split: str = "calibration",
    flip_labels: bool = False,
) -> SplitBundle:
    """Build a synthetic 3-model SplitBundle with easy, rescuable-medium, and expensive-L5-trap clusters."""
    rng = np.random.default_rng(seed)
    qids = [f"{dataset}-q{i:04d}" for i in range(n)]
    difficulties: list[int] = []

    gens_by_m: dict[str, list[GenerationRecord]] = {"0.5B": [], "1.5B": [], "7B": []}
    grades_by_m: dict[str, list[GradeRecord]] = {"0.5B": [], "1.5B": [], "7B": []}
    ok_by_m: dict[str, list[float]] = {"0.5B": [], "1.5B": [], "7B": []}
    cost_flops: dict[str, list[float]] = {"0.5B": [], "1.5B": [], "7B": []}
    cost_kin: dict[str, list[float]] = {"0.5B": [], "1.5B": [], "7B": []}

    for i in range(n):
        bucket = i % 10
        if bucket < 4:
            # Easy: 0.5B sometimes right, 1.5B right, 7B right, cheap
            lv = 1 + (i % 2)
            y05 = float(rng.random() < 0.70)
            y15 = 1.0
            y7b = 1.0
            lp15 = float(rng.normal(-0.08, 0.03))
            ent15 = float(max(0.01, rng.normal(0.10, 0.03)))
            mgn15 = float(max(0.10, rng.normal(2.8, 0.3)))
            tok15 = int(rng.integers(120, 220))
            trunc15 = False
            c7b_mult = float(rng.uniform(0.65, 0.85))
        elif bucket < 7:
            # Medium rescuable: 1.5B wrong, 7B RIGHT, moderate uncertainty, CHEAP 7B
            lv = 3
            y05 = 0.0
            y15 = 0.0
            y7b = 1.0
            lp15 = float(rng.normal(-0.45, 0.06))
            ent15 = float(max(0.05, rng.normal(0.55, 0.08)))
            mgn15 = float(max(0.05, rng.normal(1.1, 0.15)))
            tok15 = int(rng.integers(240, 380))
            trunc15 = False
            c7b_mult = float(rng.uniform(0.45, 0.65))
        else:
            # Hard L5 unsolvable trap: 1.5B wrong, 7B ALSO WRONG, extreme uncertainty & EXPENSIVE 7B
            lv = 5
            y05 = 0.0
            y15 = 0.0
            y7b = 0.0
            lp15 = float(rng.normal(-1.40, 0.10))
            ent15 = float(max(0.20, rng.normal(1.60, 0.15)))
            mgn15 = float(max(0.01, rng.normal(0.20, 0.05)))
            tok15 = int(rng.integers(1400, 2048))
            trunc15 = True
            c7b_mult = float(rng.uniform(1.80, 2.30))

        difficulties.append(lv)
        if flip_labels:
            y05, y15, y7b = 1.0 - y05, 1.0 - y15, 1.0 - y7b

        for m, y_val, lp_base, ent_base, mgn_base, tok_val, is_tr, c_scale in (
            ("0.5B", y05, lp15 - 0.2, ent15 + 0.15, max(0.02, mgn15 - 0.2), max(80, tok15 // 2), False, 0.07 * c7b_mult),
            ("1.5B", y15, lp15, ent15, mgn15, tok15, trunc15, 0.20 * c7b_mult),
            ("7B", y7b, lp15 + 0.2, max(0.02, ent15 * 0.6), mgn15 + 0.4, int(350 * c7b_mult), False, 1.0 * c7b_mult),
        ):
            lps = LogprobStats(
                n_tokens=tok_val,
                mean_logprob=lp_base,
                sum_logprob=lp_base * tok_val,
                min_logprob=lp_base - 1.2,
                p05_logprob=lp_base - 0.6,
                p10_logprob=lp_base - 0.4,
                bottom10_window_conf=lp_base - 0.35,
                min_window_conf=lp_base - 0.55,
                tail32_mean_logprob=lp_base - 0.10,
                mean_entropy=ent_base,
                max_entropy=ent_base + 0.8,
                p90_entropy=ent_base + 0.4,
                mean_margin=mgn_base,
                p10_margin=max(0.0, mgn_base * 0.4),
            )
            gen = GenerationRecord(
                question_id=qids[i],
                dataset=dataset,
                split=split,
                difficulty=lv,
                sample_idx=0,
                prompt_tokens=80,
                completion_tokens=tok_val,
                finish_reason="length" if is_tr else "stop",
                raw_text="Looping..." if is_tr else "Step 1: \\boxed{42}",
                logprob_stats=lps,
                ttft_ms=10.0,
                e2e_latency_ms=100.0,
                wave_id=0,
            )
            strict_ok = False if is_tr else bool(y_val >= 0.5)
            grade = GradeRecord(
                question_id=qids[i],
                sample_idx=0,
                pred=None if is_tr else "42",
                gold="42",
                extraction_method="none" if is_tr else "boxed",
                grade_method="string" if strict_ok else "different",
                is_truncated=is_tr,
                extracted_correct=strict_ok,
                strict_correct=strict_ok,
            )
            gens_by_m[m].append(gen)
            grades_by_m[m].append(grade)
            ok_by_m[m].append(1.0 if strict_ok else 0.0)
            cost_flops[m].append(c_scale * 1e13)
            cost_kin[m].append(c_scale * 1.4e13)

    models_data = {
        m: ModelSplitData(
            model_key=m,
            generations=gens_by_m[m],
            grades=grades_by_m[m],
            strict_correct=np.array(ok_by_m[m], dtype=np.float64),
            costs={
                "flops_prefix_cached": np.array(cost_flops[m], dtype=np.float64),
                "kinetics_eflops": np.array(cost_kin[m], dtype=np.float64),
            },
        )
        for m in ("0.5B", "1.5B", "7B")
    }
    return SplitBundle(
        dataset=dataset,
        split=split,
        question_ids=qids,
        difficulties=difficulties,
        models=models_data,
    )


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Bitwise Identity Test
# ---------------------------------------------------------------------------
def test_zero_leakage_bitwise_identity_when_eval_labels_flipped():
    """Flipping ALL labels in eval_split must leave every fitted weight & threshold bitwise identical."""
    train_bundle = _make_synthetic_bundle(120, seed=101, dataset="cal", split="calibration")
    eval_orig = _make_synthetic_bundle(80, seed=202, dataset="eval", split="test", flip_labels=False)
    eval_flipped = _make_synthetic_bundle(80, seed=202, dataset="eval", split="test", flip_labels=True)
    budgets = [0.35, 0.50, 0.75]
    axis = "flops_prefix_cached"

    policy_factories = [
        lambda: NaiveNLLPolicy(seed=42),
        lambda: LocalUncertaintyPolicy(seed=42),
        lambda: RescuabilityPolicy(seed=42),
        lambda: CostAware2TierPolicy(seed=42),
        lambda: CostAware3TierPolicy(seed=42, grid_quantiles=15),
    ]

    for make_pol in policy_factories:
        p1 = make_pol().fit(train_bundle, budgets=budgets, axis=axis)
        p2 = make_pol().fit(train_bundle, budgets=budgets, axis=axis)
        # Route on original vs completely label-flipped eval bundles
        for b in budgets:
            d1 = p1.route(eval_orig, budget=b, axis=axis)
            d2 = p2.route(eval_flipped, budget=b, axis=axis)
            # Routing decisions depend ONLY on features & frozen thresholds, never eval labels
            assert np.array_equal(d1.escalation_prob, d2.escalation_prob)
        # Frozen weights and thresholds must match bitwise
        assert p1.get_frozen_state() == p2.get_frozen_state()


# ---------------------------------------------------------------------------
# 2. Realized-Cost Alignment Anti-Cheating Test
# ---------------------------------------------------------------------------
def test_evaluator_aligns_static_frontier_to_realized_cost_not_target():
    """If target=0.50x but realized eval cost=0.58x, evaluator MUST compare against B0(0.58x)."""
    eval_bundle = _make_synthetic_bundle(50, seed=7, dataset="eval", split="test")
    axis = "flops_prefix_cached"
    unit = eval_bundle.cost_unit(axis)

    frontier = StaticFrontier(
        [
            StaticPolicyPoint(
                name="1.5B greedy",
                per_q_cost=np.full(50, 0.20, dtype=np.float64),
                per_q_acc=np.full(50, 0.50, dtype=np.float64),
            ),
            StaticPolicyPoint(
                name="7B greedy",
                per_q_cost=np.full(50, 1.00, dtype=np.float64),
                per_q_acc=np.full(50, 0.90, dtype=np.float64),
            ),
        ]
    )
    # Policy targeted 0.50x, but actually spent 0.58x on eval
    decision = CascadeDecisionResult(
        method="synthetic_shifted",
        target_budget_x=0.50,
        feasible=True,
        escalation_prob=np.full(50, 0.38, dtype=np.float64),
        per_q_acc=np.full(50, 0.72, dtype=np.float64),
        per_q_cost=np.full(50, 0.58 * unit, dtype=np.float64),
        stage_details={"first_stage_model": "1.5B"},
    )
    res = evaluate_decision(
        decision,
        eval_bundle,
        axis=axis,
        static_frontier=frontier,
        n_boot=200,
        seed=42,
    )
    expected_at_058 = frontier.accuracy_at(0.58)
    expected_at_050 = frontier.accuracy_at(0.50)
    assert res["realized_cost_x"] == pytest.approx(0.58, abs=1e-12)
    assert res["static_frontier_acc_at_realized_cost"] == pytest.approx(expected_at_058, abs=1e-12)
    assert abs(res["static_frontier_acc_at_realized_cost"] - expected_at_050) > 0.03
    assert res["delta_pp"] == pytest.approx(100.0 * (0.72 - expected_at_058), abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Static Upper Concave Frontier Mathematical Properties
# ---------------------------------------------------------------------------
def test_static_upper_concave_frontier_properties():
    frontier = StaticFrontier.from_scalars(
        [
            (0.07, 0.30, "0.5B greedy"),
            (0.14, 0.28, "dominated_lower_acc"),     # dominated by 0.5B greedy
            (0.20, 0.55, "1.5B greedy"),
            (0.20, 0.45, "dominated_same_cost"),     # same cost, lower acc
            (0.50, 0.62, "below_concave_chord"),     # below chord from (0.20,0.55) to (1.00,0.80) -> chord is 0.64375
            (1.00, 0.80, "7B greedy"),
            (4.00, 0.85, "7B vote@4"),
        ]
    )
    names = [v.name for v in frontier.vertices]
    assert names == ["0.5B greedy", "1.5B greedy", "7B greedy", "7B vote@4"]

    # Monotone non-decreasing accuracy and non-increasing slopes (upper concavity)
    costs = [v.mean_cost for v in frontier.vertices]
    accs = [v.mean_acc for v in frontier.vertices]
    assert all(costs[i] < costs[i + 1] for i in range(len(costs) - 1))
    assert all(accs[i] < accs[i + 1] for i in range(len(accs) - 1))
    slopes = [(accs[i + 1] - accs[i]) / (costs[i + 1] - costs[i]) for i in range(len(costs) - 1)]
    assert all(slopes[i] >= slopes[i + 1] - 1e-12 for i in range(len(slopes) - 1))

    # Exact endpoint matching
    assert frontier.accuracy_at(0.07) == pytest.approx(0.30, abs=1e-12)
    assert frontier.accuracy_at(4.00) == pytest.approx(0.85, abs=1e-12)
    assert frontier.accuracy_at(0.60) == pytest.approx(0.55 + 0.5 * (0.80 - 0.55), abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Oracle Upper Bound Dominance Test
# ---------------------------------------------------------------------------
def test_oracle_dominates_all_feasible_policies_at_matched_cost():
    train_b = _make_synthetic_bundle(150, seed=11, dataset="cal", split="calibration")
    eval_b = _make_synthetic_bundle(100, seed=22, dataset="eval", split="test")
    axis = "flops_prefix_cached"
    unit = eval_b.cost_unit(axis)

    for pol_cls in (NaiveNLLPolicy, LocalUncertaintyPolicy, RescuabilityPolicy, CostAware2TierPolicy):
        pol = pol_cls(seed=42).fit(train_b, budgets=[0.50], axis=axis)
        dec = pol.route(eval_b, budget=0.50, axis=axis)
        realized_x = float(np.mean(dec.per_q_cost) / unit)
        oracle = OracleCascade.solve_2tier(
            y_small=eval_b.models["1.5B"].strict_correct,
            y_large=eval_b.models["7B"].strict_correct,
            c_small_raw=eval_b.models["1.5B"].costs[axis],
            c_large_raw=eval_b.models["7B"].costs[axis],
            target_budget_x=realized_x,
        )
        assert oracle.feasible is True
        assert float(np.mean(oracle.per_q_acc)) >= float(np.mean(dec.per_q_acc)) - 1e-12

    pol3 = CostAware3TierPolicy(seed=42, grid_quantiles=15).fit(train_b, budgets=[0.50], axis=axis)
    dec3 = pol3.route(eval_b, budget=0.50, axis=axis)
    realized_3x = float(np.mean(dec3.per_q_cost) / unit)
    oracle3 = OracleCascade.solve_3tier(
        y_05=eval_b.models["0.5B"].strict_correct,
        y_15=eval_b.models["1.5B"].strict_correct,
        y_7b=eval_b.models["7B"].strict_correct,
        c_05_raw=eval_b.models["0.5B"].costs[axis],
        c_15_raw=eval_b.models["1.5B"].costs[axis],
        c_7b_raw=eval_b.models["7B"].costs[axis],
        target_budget_x=realized_3x,
    )
    assert oracle3.feasible is True
    assert float(np.mean(oracle3.per_q_acc)) >= float(np.mean(dec3.per_q_acc)) - 1e-9


# ---------------------------------------------------------------------------
# 5. Cost-Aware Anti-Selection Advantage Test (A4 strictly beats A2)
# ---------------------------------------------------------------------------
def test_cost_aware_a4_strictly_beats_local_uncertainty_a2_on_l5_traps():
    """With expensive unsolvable L5 traps, A4 skips traps to rescue cheap medium questions, beating A2."""
    train_b = _make_synthetic_bundle(250, seed=31, dataset="cal", split="calibration")
    eval_b = _make_synthetic_bundle(200, seed=32, dataset="eval", split="test")
    axis = "flops_prefix_cached"
    budget = 0.45

    a2 = LocalUncertaintyPolicy(seed=42).fit(train_b, budgets=[budget], axis=axis)
    a4 = CostAware2TierPolicy(seed=42).fit(train_b, budgets=[budget], axis=axis)

    dec_a2 = a2.route(eval_b, budget=budget, axis=axis)
    dec_a4 = a4.route(eval_b, budget=budget, axis=axis)

    acc_a2 = float(np.mean(dec_a2.per_q_acc))
    acc_a4 = float(np.mean(dec_a4.per_q_acc))
    # A2 wastes budget escalating 2x-cost unsolvable L5 traps; A4 rescues the 30% medium questions.
    assert acc_a4 > acc_a2 + 0.15, f"Expected A4 ({acc_a4:.3f}) >> A2 ({acc_a2:.3f})"


# ---------------------------------------------------------------------------
# Offline trace window recomputation helper test
# ---------------------------------------------------------------------------
def test_recompute_window_features_from_traces_sensitivity():
    sigs = [TokenSignal(chosen_lp=-0.1 * ((i % 4) + 1), entropy=0.2, margin=0.8) for i in range(64)]
    traces = [make_trace_record("q1", 0, sigs, decimals=3)]
    for w in (16, 32, 64):
        ovr = recompute_window_features_from_traces(traces, window_size=w)
        assert ("q1", 0) in ovr
        assert math.isfinite(ovr[("q1", 0)]["bottom10_window_conf"])
        assert math.isfinite(ovr[("q1", 0)]["min_window_conf"])


# ---------------------------------------------------------------------------
# 6. End-to-End Mock Full Pipeline Test: 01 -> 02 -> 03 -> 04
# ---------------------------------------------------------------------------
def test_end_to_end_mock_pipeline_01_to_04(tmp_path):
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    eval_dir = tmp_path / "eval"

    # 01: Prepare all 5 mock splits
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/01_prepare_data.py"), "--mock", "--output-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=True,
    )

    # 02: Run ALL 21 configured presets with MockRunner (--limit 30)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/02_run_inference.py"),
            "--all",
            "--backend",
            "mock",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(runs_dir),
            "--limit",
            "30",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # 03: Grade all 21 generated runs offline
    run_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    assert len(run_dirs) == 21
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/03_grade_outputs.py"),
            "--run-dir",
            *[str(p) for p in run_dirs],
            "--data-dir",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # 04: Run full offline zero-leakage routing ablation across all 3 benchmarks & both axes
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/04_eval_routing.py"),
            "--runs-dir",
            str(runs_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(eval_dir),
            "--axes",
            "flops_prefix_cached",
            "kinetics_eflops",
            "--bootstrap",
            "200",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    json_path = eval_dir / "ablation_summary.json"
    csv_path = eval_dir / "ablation_summary.csv"
    md_path = eval_dir / "ablation_report.md"
    assert json_path.exists() and csv_path.exists() and md_path.exists()

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(summary["benchmarks"]) == {"math500", "gsm8k_test", "gsm_symbolic"}
    for bench_data in summary["benchmarks"].values():
        assert set(bench_data["axes"]) == {"flops_prefix_cached", "kinetics_eflops"}

    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) > 0
    for row in rows:
        for col in (
            "realized_cost_x",
            "realized_acc",
            "escalation_rate",
            "static_frontier_acc_at_realized_cost",
            "delta_pp",
            "ci95_low_pp",
            "ci95_high_pp",
        ):
            val = float(row[col])
            assert math.isfinite(val), f"Found non-finite {col}={val} in {row}"

    report_text = md_path.read_text(encoding="utf-8")
    assert "Benchmark: `math500`" in report_text
    assert "Difficulty Breakdown" in report_text
