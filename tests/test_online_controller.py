"""Mathematical invariant tests for zero-label OnlineDualBudgetController (A4_online_dual)."""

from __future__ import annotations

import numpy as np
import pytest

from cascade.routing.controller import OnlineDualBudgetController, OnlineDualConfig
from cascade.routing.policy import CostAware2TierPolicy, ModelSplitData, SplitBundle
from cascade.schemas import GenerationRecord, GradeRecord, LogprobStats


def _make_ood_synthetic_bundle(
    n: int,
    *,
    seed: int,
    dataset: str = "syn_ood",
    split: str = "test",
    confidence_shift: float = 0.0,
    flip_labels: bool = False,
    cost_scale: float = 1e13,
) -> SplitBundle:
    """Build a synthetic 3-model SplitBundle with optional OOD downward confidence shift.

    When `confidence_shift > 0`, stage-1 (`1.5B`) logprobs and margins shift downward while
    entropies shift upward—mimicking zero-shot OOD calibration drift (e.g. GSM-Symbolic).
    """
    rng = np.random.default_rng(seed)
    qids = [f"{dataset}-q{i:04d}" for i in range(n)]
    difficulties: list[int] = []

    gens_by_m: dict[str, list[GenerationRecord]] = {"0.5B": [], "1.5B": [], "7B": []}
    grades_by_m: dict[str, list[GradeRecord]] = {"0.5B": [], "1.5B": [], "7B": []}
    ok_by_m: dict[str, list[float]] = {"0.5B": [], "1.5B": [], "7B": []}
    cost_flops: dict[str, list[float]] = {"0.5B": [], "1.5B": [], "7B": []}
    cost_usd: dict[str, list[float]] = {"0.5B": [], "1.5B": [], "7B": []}

    for i in range(n):
        # Continuous latent difficulty z in [0, 1] so the calibrated rescue score has smooth density
        z = float(rng.uniform(0.0, 1.0))
        lv = min(5, 1 + int(z * 5))
        p_15_err = 1.0 / (1.0 + np.exp(-6.0 * (z - 0.62)))
        y15 = float(rng.random() >= p_15_err)
        y7b = 1.0 if (y15 >= 0.5 or rng.random() < 0.80) else 0.0
        y05 = float(y15 >= 0.5 and rng.random() < 0.65)

        # Stage-1 confidence features correlated with latent difficulty + OOD shift
        lp15 = float(-0.05 - 0.55 * z - confidence_shift + rng.normal(0.0, 0.04))
        ent15 = float(max(0.01, 0.08 + 0.70 * z + 1.1 * confidence_shift + rng.normal(0.0, 0.05)))
        mgn15 = float(max(0.05, 3.0 - 2.2 * z - 1.5 * confidence_shift + rng.normal(0.0, 0.15)))
        tok15 = int(np.clip(150 + 350 * z + rng.normal(0.0, 25.0), 80, 1200))
        c7b_mult = float(np.clip(0.75 + 0.50 * z + rng.normal(0.0, 0.06), 0.45, 1.80))

        difficulties.append(lv)
        if flip_labels:
            y05, y15, y7b = 1.0 - y05, 1.0 - y15, 1.0 - y7b

        for m, y_val, lp_base, ent_base, mgn_base, tok_val, c_rel in (
            ("0.5B", y05, lp15 - 0.15, ent15 + 0.10, max(0.02, mgn15 - 0.2), max(60, tok15 // 2), 0.06 * c7b_mult),
            ("1.5B", y15, lp15, ent15, mgn15, tok15, 0.20 * c7b_mult),
            ("7B", y7b, lp15 + 0.15, max(0.02, ent15 * 0.6), mgn15 + 0.4, int(300 * c7b_mult), 1.00 * c7b_mult),
        ):
            lps = LogprobStats(
                n_tokens=tok_val,
                mean_logprob=lp_base,
                sum_logprob=lp_base * tok_val,
                min_logprob=lp_base - 0.9,
                p05_logprob=lp_base - 0.45,
                p10_logprob=lp_base - 0.30,
                bottom10_window_conf=lp_base - 0.25,
                min_window_conf=lp_base - 0.40,
                tail32_mean_logprob=lp_base - 0.08,
                mean_entropy=ent_base,
                max_entropy=ent_base + 0.6,
                p90_entropy=ent_base + 0.3,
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
                finish_reason="stop",
                raw_text="Step 1: \\boxed{42}",
                logprob_stats=lps,
                ttft_ms=10.0,
                e2e_latency_ms=100.0,
                wave_id=0,
            )
            strict_ok = bool(y_val >= 0.5)
            grade = GradeRecord(
                question_id=qids[i],
                sample_idx=0,
                pred="42",
                gold="999" if flip_labels else "42",
                extraction_method="boxed",
                grade_method="string" if strict_ok else "different",
                is_truncated=False,
                extracted_correct=strict_ok,
                strict_correct=strict_ok,
            )
            gens_by_m[m].append(gen)
            grades_by_m[m].append(grade)
            ok_by_m[m].append(1.0 if strict_ok else 0.0)
            cost_flops[m].append(c_rel * cost_scale)
            cost_usd[m].append(c_rel * 5e-4)

    models_data = {
        m: ModelSplitData(
            model_key=m,
            generations=gens_by_m[m],
            grades=grades_by_m[m],
            strict_correct=np.array(ok_by_m[m], dtype=np.float64),
            costs={
                "flops_prefix_cached": np.array(cost_flops[m], dtype=np.float64),
                "measured_usd_two_stage": np.array(cost_usd[m], dtype=np.float64),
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
# 1. Ironclad Zero-Label Leakage Test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("schedule", ["decay", "constant", "anchor"])
def test_online_dual_zero_label_leakage_bitwise_identity(schedule):
    """Flipping ALL eval labels/gold must leave escalate_mask, realized_cost_x, and lambda_t bitwise identical."""
    train_b = _make_ood_synthetic_bundle(240, seed=11, dataset="cal", split="calibration")
    eval_orig = _make_ood_synthetic_bundle(
        180, seed=22, dataset="eval", split="test", confidence_shift=0.22, flip_labels=False
    )
    eval_flipped = _make_ood_synthetic_bundle(
        180, seed=22, dataset="eval", split="test", confidence_shift=0.22, flip_labels=True
    )
    budgets = [0.35, 0.50, 0.75]
    axis = "flops_prefix_cached"

    ctrl = OnlineDualBudgetController(
        config=OnlineDualConfig(schedule=schedule, eta_0=0.35, t_0=10.0, n_permutations=5, permutation_seed=42),
        seed=42,
    ).fit(train_b, budgets=budgets, axis=axis)
    frozen_before = ctrl.get_frozen_state()

    for b in budgets:
        tr_orig = ctrl.run_stream(eval_orig, budget=b, axis=axis, stream_seed=42)
        tr_flip = ctrl.run_stream(eval_flipped, budget=b, axis=axis, stream_seed=42)

        assert np.array_equal(tr_orig.order, tr_flip.order)
        assert np.array_equal(tr_orig.escalate_mask, tr_flip.escalate_mask)
        assert np.array_equal(tr_orig.per_q_cost, tr_flip.per_q_cost)
        assert np.array_equal(tr_orig.lambda_trajectory, tr_flip.lambda_trajectory)
        assert tr_orig.realized_cost_eval_x == tr_flip.realized_cost_eval_x
        assert tr_orig.realized_cost_train_x == tr_flip.realized_cost_train_x
        # Accuracy MUST differ since all eval labels were flipped
        assert tr_orig.realized_acc != pytest.approx(tr_flip.realized_acc, abs=1e-6)

        dec_orig = ctrl.route(eval_orig, budget=b, axis=axis)
        dec_flip = ctrl.route(eval_flipped, budget=b, axis=axis)
        assert np.array_equal(dec_orig.escalation_prob, dec_flip.escalation_prob)
        assert np.array_equal(dec_orig.per_q_cost, dec_flip.per_q_cost)

    # Routing must never mutate frozen A4 heads or initial dual multipliers
    assert ctrl.get_frozen_state() == frozen_before


# ---------------------------------------------------------------------------
# 2. OOD Confidence-Shift Budget Tracking Test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("axis", ["flops_prefix_cached", "measured_usd_two_stage"])
def test_online_dual_tracks_budget_under_ood_confidence_shift(axis: str):
    """Under OOD downward confidence shift, fixed threshold overshoots (>0.12x) while online dual tracks (<0.04x)."""
    train_b = _make_ood_synthetic_bundle(350, seed=101, dataset="cal", split="calibration", confidence_shift=0.0)
    eval_ood = _make_ood_synthetic_bundle(400, seed=202, dataset="ood", split="test", confidence_shift=0.25)
    budget = 0.50
    unit_eval = eval_ood.cost_unit(axis)

    a4 = CostAware2TierPolicy(seed=42).fit(train_b, budgets=[budget], axis=axis)
    ctrl = OnlineDualBudgetController(
        config=OnlineDualConfig(eta_0=0.35, t_0=10.0, n_permutations=5, permutation_seed=42)
    ).attach_fitted_policy(a4, train_b, axis)

    dec_fixed = a4.route(eval_ood, budget=budget, axis=axis)
    dec_dual = ctrl.route(eval_ood, budget=budget, axis=axis)

    realized_fixed = float(np.mean(dec_fixed.per_q_cost) / unit_eval)
    realized_dual = float(np.mean(dec_dual.per_q_cost) / unit_eval)

    # Fixed threshold suffers large OOD overshoot
    assert abs(realized_fixed - budget) > 0.12, (
        f"Expected fixed A4 OOD overshoot > 0.12, got realized={realized_fixed:.3f} vs target={budget}"
    )
    # Online dual controller eliminates overshoot purely from unlabeled realized costs
    assert abs(realized_dual - budget) < 0.04, (
        f"Expected online dual error < 0.04, got realized={realized_dual:.3f} vs target={budget}"
    )
    # Dual multiplier must rise above initial lambda_0 to suppress OOD over-escalation
    assert dec_dual.stage_details["final_lambda"] > dec_dual.stage_details["initial_lambda"]
    # 5-permutation average must also stay strictly within tolerance
    perm_stats = dec_dual.stage_details["permutation_robustness"]
    assert abs(perm_stats["mean_budget_error_x"]) < 0.04


# ---------------------------------------------------------------------------
# 3. Stream-Order Determinism & Multi-Permutation Convergence Test
# ---------------------------------------------------------------------------
def test_online_dual_determinism_and_stream_order_convergence():
    """Same seed produces bitwise-identical outputs; changing stream order preserves budget convergence."""
    train_b = _make_ood_synthetic_bundle(300, seed=55, dataset="cal", split="calibration", confidence_shift=0.0)
    eval_ood = _make_ood_synthetic_bundle(360, seed=66, dataset="ood", split="test", confidence_shift=0.22)
    axis = "flops_prefix_cached"
    budget = 0.50

    ctrl = OnlineDualBudgetController(
        config=OnlineDualConfig(eta_0=0.35, t_0=10.0, n_permutations=5, permutation_seed=42),
        seed=42,
    ).fit(train_b, budgets=[budget], axis=axis)

    # Determinism: identical seed -> bitwise identical trace & route decision
    t1 = ctrl.run_stream(eval_ood, budget=budget, axis=axis, stream_seed=77)
    t2 = ctrl.run_stream(eval_ood, budget=budget, axis=axis, stream_seed=77)
    assert np.array_equal(t1.order, t2.order)
    assert np.array_equal(t1.escalate_mask, t2.escalate_mask)
    assert np.array_equal(t1.lambda_trajectory, t2.lambda_trajectory)
    assert np.array_equal(t1.per_q_cost, t2.per_q_cost)

    d1 = ctrl.route(eval_ood, budget=budget, axis=axis)
    d2 = ctrl.route(eval_ood, budget=budget, axis=axis)
    assert np.array_equal(d1.escalation_prob, d2.escalation_prob)
    assert d1.stage_details == d2.stage_details

    # Different stream orders (5 random seeds + identity + reverse) all converge within tolerance
    n = len(eval_ood.question_ids)
    orders = [
        np.random.default_rng(s).permutation(n) for s in (10, 11, 12, 13, 14)
    ] + [np.arange(n), np.arange(n - 1, -1, -1)]
    realized_costs = []
    for ord_arr in orders:
        tr = ctrl.run_stream(eval_ood, budget=budget, axis=axis, stream_order=ord_arr)
        realized_costs.append(tr.realized_cost_eval_x)
        assert abs(tr.realized_cost_eval_x - budget) < 0.04, (
            f"Stream order failed to converge: realized={tr.realized_cost_eval_x:.4f} vs {budget}"
        )

    assert float(np.std(realized_costs)) < 0.025


# ---------------------------------------------------------------------------
# 4. Infeasible Budget & Config Validation Guardrails
# ---------------------------------------------------------------------------
def test_online_dual_infeasible_budget_and_config_validation():
    train_b = _make_ood_synthetic_bundle(120, seed=1, dataset="cal", split="calibration")
    eval_b = _make_ood_synthetic_bundle(80, seed=2, dataset="eval", split="test")
    axis = "flops_prefix_cached"

    # Stage-1 1.5B costs ~0.20x, so budget=0.10x is infeasible
    ctrl = OnlineDualBudgetController(seed=42).fit(train_b, budgets=[0.10], axis=axis)
    dec = ctrl.route(eval_b, budget=0.10, axis=axis)
    assert dec.feasible is False
    assert np.all(dec.escalation_prob == 0.0)
    assert dec.stage_details["reason"] == "first_stage_exceeds_budget"

    with pytest.raises(ValueError):
        OnlineDualConfig(eta_0=0.0)
    with pytest.raises(ValueError):
        OnlineDualConfig(t_0=-1.0)
    with pytest.raises(ValueError):
        OnlineDualConfig(lambda_min=2.0, lambda_max=1.0)


def test_bad_order_and_bad_schedule():
    with pytest.raises(ValueError, match="schedule"):
        OnlineDualConfig(schedule="invalid")
    train = _make_ood_synthetic_bundle(80, seed=11, dataset="cal", split="calibration")
    test = _make_ood_synthetic_bundle(4, seed=12, dataset="eval", split="test")
    axis = "flops_prefix_cached"
    ctrl = OnlineDualBudgetController().fit(train, [.5], axis)
    for order in ([-1, 0, 1, 2], [0.5, 1, 2, 3], [0, 1, 1, 3], [0, 1, 2, 4]):
        with pytest.raises(ValueError, match="permutation"):
            ctrl.run_stream(test, budget=.5, axis=axis, stream_order=order)
