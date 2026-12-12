#!/usr/bin/env python3
"""Stage 4: 100% offline zero-leakage routing calibration, ablation, and diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from cascade.accounting.flops import DEFAULT_MODELS_CONFIG
from cascade.accounting.serving import (
    MEASURED_AXIS_TO_REGIME,
    ServingCostModel,
    load_serving_benchmark,
)
from cascade.data.loaders import assert_disjoint, read_problems_jsonl
from cascade.routing.baselines import ConsistencyCascadeBaseline, OracleCascade
from cascade.routing.controller import OnlineDualBudgetController, OnlineDualConfig
from cascade.routing.evaluator import (
    build_static_frontier_for_bundle,
    evaluate_decision,
    load_sample_pool_for_bundle,
    load_split_bundle,
)
from cascade.routing.policy import (
    CostAware2TierPolicy,
    CostAware3TierPolicy,
    LocalUncertaintyPolicy,
    NaiveNLLPolicy,
    RescuabilityPolicy,
    SplitBundle,
)

DEFAULT_ROUTING_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "routing.yaml"

CSV_FIELDS = [
    "dataset",
    "fit_split",
    "axis",
    "method",
    "target_budget_x",
    "feasible",
    "n_questions",
    "realized_cost_x",
    "budget_error_x",
    "realized_acc",
    "escalation_rate",
    "static_frontier_acc_at_realized_cost",
    "delta_pp",
    "ci95_low_pp",
    "ci95_high_pp",
    "significant_positive",
    "static_left",
    "static_right",
    "static_weight_right",
]


def _load_routing_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "benchmarks" not in data or "budgets" not in data:
        raise ValueError(f"Invalid routing config at {path}")
    return data


def _render_markdown_report(
    summary: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Offline Routing & Controlled Ablation Report",
        "",
        f"- **Seed**: `{summary['seed']}`",
        f"- **Bootstrap samples**: `{summary['bootstrap_samples']}`",
        f"- **Cost axes**: `{', '.join(summary['axes'])}`",
        f"- **Target budgets**: `{summary['budgets']}`",
        "",
    ]

    for bench_name, bench_data in summary["benchmarks"].items():
        lines.append(f"## Benchmark: `{bench_name}` (fit: `{bench_data['fit_split']}`, n={bench_data['n_eval']})")
        lines.append("")
        for axis, axis_data in bench_data["axes"].items():
            lines.append(f"### Cost Axis: `{axis}`")
            lines.append("")
            hull_str = " → ".join(
                f"{v['name']} ({v['cost_x']:.3f}×, {100 * v['accuracy']:.1f}%)"
                for v in axis_data["static_frontier_vertices"]
            )
            lines.append(f"- **B0 Static Upper Concave Frontier**: {hull_str}")
            lines.append("")
            lines.append(
                "| Target | Method | Feasible | Realized Cost | Budget Err | Acc (%) | B0 @ Realized (%) | Delta (pp) | 95% CI (pp) | Esc (%) |"
            )
            lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for row in axis_data["results"]:
                ci = f"[{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}]"
                berr = float(row.get("budget_error_x", row["realized_cost_x"] - row["target_budget_x"]))
                lines.append(
                    f"| {row['target_budget_x']:.2f}× | `{row['method']}` | "
                    f"{'yes' if row['feasible'] else 'no'} | {row['realized_cost_x']:.3f}× | "
                    f"{berr:+.3f}× | "
                    f"{100 * row['realized_acc']:.2f} | "
                    f"{100 * row['static_frontier_acc_at_realized_cost']:.2f} | "
                    f"{row['delta_pp']:+.2f} | {ci} | {100 * row['escalation_rate']:.1f} |"
                )
            lines.append("")

            # Multi-permutation robustness summary for A4_online_dual
            online_rows = [
                r
                for r in axis_data["results"]
                if r["method"] == "A4_online_dual"
                and "permutation_robustness" in (r.get("stage_details") or {})
            ]
            if online_rows:
                n_perm = online_rows[0]["stage_details"]["permutation_robustness"]["n_permutations"]
                lines.append(
                    f"#### Online Dual Multi-Permutation Robustness (`A4_online_dual`, {n_perm} random stream orders)"
                )
                lines.append("")
                lines.append(
                    "| Target | Feasible | Mean Cost ± SD | Mean Budget Err | Mean Acc ± SD (%) | Id-Order Cost | Id-Order Acc (%) | λ0 → λ_final |"
                )
                lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
                for r in online_rows:
                    sd = r["stage_details"]
                    pr = sd["permutation_robustness"]
                    lines.append(
                        f"| {r['target_budget_x']:.2f}× | {'yes' if r['feasible'] else 'no'} | "
                        f"{pr['mean_realized_cost_x']:.3f}× ± {pr['std_realized_cost_x']:.3f}× | "
                        f"{pr['mean_budget_error_x']:+.3f}× | "
                        f"{100 * pr['mean_acc']:.2f} ± {100 * pr['std_acc']:.2f} | "
                        f"{pr['identity_order_realized_cost_x']:.3f}× | "
                        f"{100 * pr['identity_order_acc']:.2f} | "
                        f"{sd['initial_lambda']:.3f} → {sd['final_lambda']:.3f} |"
                    )
                lines.append("")

            # Difficulty breakdown table at 0.50x (or first budget) for A4 if available
            diag_rows = [
                r
                for r in axis_data["results"]
                if r["method"] == "A4_cost_aware_2tier" and "by_difficulty" in r
            ]
            if diag_rows:
                chosen = next((r for r in diag_rows if abs(r["target_budget_x"] - 0.50) < 1e-6), diag_rows[0])
                lines.append(
                    f"#### Difficulty Breakdown (`{chosen['method']}` @ target {chosen['target_budget_x']:.2f}×, "
                    f"realized {chosen['realized_cost_x']:.3f}×)"
                )
                lines.append("")
                lines.append("| Level | N | Esc (%) | Policy Acc (%) | B0 Acc (%) | Delta (pp) | Rescue (%) | Mean 7B Cost |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
                for lv_key, lv_info in chosen["by_difficulty"].items():
                    lines.append(
                        f"| {lv_key} | {lv_info['n']} | {100 * lv_info['escalation_rate']:.1f} | "
                        f"{100 * lv_info['policy_acc']:.1f} | {100 * lv_info['static_acc_at_realized_cost']:.1f} | "
                        f"{lv_info['delta_pp']:+.2f} | {100 * lv_info['rescue_rate']:.1f} | "
                        f"{lv_info['mean_7b_cost_x']:.3f}× |"
                    )
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_ablation(
    *,
    config_path: Path = DEFAULT_ROUTING_CONFIG,
    runs_dir: Path = Path("artifacts/runs"),
    data_dir: Path = Path("data"),
    output_dir: Path = Path("artifacts/eval"),
    models_config_path: Path = DEFAULT_MODELS_CONFIG,
    axes_override: Optional[list[str]] = None,
    bootstrap_override: Optional[int] = None,
    benchmarks_override: Optional[list[str]] = None,
    use_math_verify: bool = True,
    serving_benchmark_path: Optional[Path] = None,
    pricing_tier: Optional[str] = None,
) -> dict[str, Any]:
    """Run complete offline zero-leakage routing ablation across benchmarks, budgets, and axes."""
    cfg = _load_routing_config(config_path)
    seed = int(cfg.get("seed", 42))
    n_boot = int(bootstrap_override if bootstrap_override is not None else cfg.get("bootstrap_samples", 10_000))
    budgets = [float(b) for b in cfg["budgets"]]
    axes = list(axes_override) if axes_override else list(cfg["cost_axes"])

    serving_cost_model: Optional[ServingCostModel] = None
    if serving_benchmark_path is not None:
        artifact = load_serving_benchmark(serving_benchmark_path)
        serving_cost_model = ServingCostModel(artifact, default_pricing_tier=pricing_tier)
        avail = serving_cost_model.available_regimes()
        for axis_name, regime in MEASURED_AXIS_TO_REGIME.items():
            if regime in avail and axis_name not in axes:
                axes.append(axis_name)

    cal_cfg = cfg.get("calibration", {})
    cv_folds = int(cal_cfg.get("cv_folds", 5))
    lo, hi, n_alphas = cal_cfg.get("ridge_alphas_logspace", [-2.0, 4.0, 25])
    ridge_alphas = np.logspace(float(lo), float(hi), int(n_alphas))
    cost_floor_ratio = float(cal_cfg.get("cost_floor_ratio", 0.05))
    grid_quantiles = int(cal_cfg.get("three_tier_grid_quantiles", 25))
    window_size = int(cal_cfg.get("window_size", 32))

    ctrl_cfg_raw = cfg.get("online_controller", {})
    online_ctrl_cfg = OnlineDualConfig(
        schedule=str(ctrl_cfg_raw.get("schedule", "decay")),
        eta_0=float(ctrl_cfg_raw.get("eta_0", 0.35)),
        t_0=float(ctrl_cfg_raw.get("t_0", 10.0)),
        lambda_min=float(ctrl_cfg_raw.get("lambda_min", 0.0)),
        lambda_max=float(ctrl_cfg_raw.get("lambda_max", 10.0)),
        n_permutations=int(ctrl_cfg_raw.get("n_permutations", 5)),
        permutation_seed=int(ctrl_cfg_raw.get("permutation_seed", seed)),
    )

    templates = cfg.get("run_templates", {})
    greedy_tpl = str(templates.get("greedy", "greedy_{model_lower}_{split}"))
    sample4_tpl = str(templates.get("sample4", "sample4_{model_lower}_{split}"))

    selected_benchmarks = (
        {k: cfg["benchmarks"][k] for k in benchmarks_override}
        if benchmarks_override
        else dict(cfg["benchmarks"])
    )

    bundle_cache: dict[str, SplitBundle] = {}

    def _get_bundle(split_name: str, split_role: str) -> SplitBundle:
        if split_name not in bundle_cache:
            bundle_cache[split_name] = load_split_bundle(
                dataset=split_name,
                split_label=split_role,
                runs_dir=runs_dir,
                data_dir=data_dir,
                models_config_path=models_config_path,
                greedy_template=greedy_tpl,
                window_size=window_size,
                serving_cost_model=serving_cost_model,
            )
        return bundle_cache[split_name]

    all_flat_rows: list[dict[str, Any]] = []
    benchmarks_out: dict[str, Any] = {}

    for bench_name, bench_spec in selected_benchmarks.items():
        fit_split = str(bench_spec["fit_split"])
        eval_split = str(bench_spec["eval_split"])

        # Hard zero-leakage verification between calibration and evaluation datasets
        assert_disjoint(
            read_problems_jsonl(data_dir / f"{fit_split}.jsonl"),
            read_problems_jsonl(data_dir / f"{eval_split}.jsonl"),
        )

        train_bundle = _get_bundle(fit_split, "calibration")
        eval_bundle = _get_bundle(eval_split, "test")

        # Load optional sample4 baseline pools on eval_split
        sample_pools: dict[str, Optional[dict[str, Any]]] = {}
        for m_key in ("0.5B", "1.5B"):
            s_run_name = sample4_tpl.format(model_lower=m_key.lower(), split=eval_split)
            sample_pools[m_key] = load_sample_pool_for_bundle(
                bundle=eval_bundle,
                model_key=m_key,
                run_dir=runs_dir / s_run_name,
                models_config_path=models_config_path,
                use_math_verify=use_math_verify,
                serving_cost_model=serving_cost_model,
            )

        axes_out: dict[str, Any] = {}
        for axis in axes:
            static_frontier = build_static_frontier_for_bundle(
                eval_bundle, axis, sample_pools=sample_pools
            )

            # Instantiate & fit all 5 single-pass policies STRICTLY on train_bundle
            a4_policy = CostAware2TierPolicy(
                seed=seed,
                cv_folds=cv_folds,
                cost_floor_ratio=cost_floor_ratio,
                ridge_alphas=ridge_alphas,
            )
            policies = [
                NaiveNLLPolicy(seed=seed, cv_folds=cv_folds),
                LocalUncertaintyPolicy(seed=seed, cv_folds=cv_folds),
                RescuabilityPolicy(seed=seed, cv_folds=cv_folds),
                a4_policy,
                CostAware3TierPolicy(
                    seed=seed,
                    cv_folds=cv_folds,
                    cost_floor_ratio=cost_floor_ratio,
                    grid_quantiles=grid_quantiles,
                    ridge_alphas=ridge_alphas,
                ),
            ]
            for policy in policies:
                policy.fit(train_bundle, budgets=budgets, axis=axis)

            online_dual = OnlineDualBudgetController(config=online_ctrl_cfg).attach_fitted_policy(
                a4_policy, train_bundle, axis
            )

            axis_results: list[dict[str, Any]] = []
            eval_ref_axis = eval_bundle.reference_cost_axis(axis)
            eval_unit = eval_bundle.cost_unit(axis)
            eval_ref_7b_raw = eval_bundle.models["7B"].costs[eval_ref_axis]
            for budget in budgets:
                # B1 Consistency Cascade baselines (when sample4 pools are present)
                for m_key in ("0.5B", "1.5B"):
                    pool_info = sample_pools.get(m_key)
                    if pool_info is None:
                        continue
                    b1 = ConsistencyCascadeBaseline(first_stage_model=m_key, k=pool_info["k"])
                    b1_dec = b1.evaluate_oof_2fold(
                        max_votes=pool_info["max_votes"],
                        first_acc=pool_info["vote_acc"],
                        first_cost_raw=pool_info["costs"][axis],
                        large_acc=eval_bundle.models["7B"].strict_correct,
                        large_cost_raw=eval_bundle.models["7B"].costs[axis],
                        difficulties=eval_bundle.difficulties,
                        target_budget_x=budget,
                        seed=seed,
                        unit_cost_raw=eval_ref_7b_raw,
                    )
                    ev = evaluate_decision(
                        b1_dec,
                        eval_bundle,
                        axis=axis,
                        static_frontier=static_frontier,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    axis_results.append(ev)

                # A1-A5 single-pass calibrated policies (read-only route on eval_bundle),
                # with A4_online_dual evaluated right alongside fixed-threshold A4_cost_aware_2tier.
                for policy in policies:
                    dec = policy.route(eval_bundle, budget=budget, axis=axis)
                    ev = evaluate_decision(
                        dec,
                        eval_bundle,
                        axis=axis,
                        static_frontier=static_frontier,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    axis_results.append(ev)
                    if policy is a4_policy:
                        dec_dual = online_dual.route(eval_bundle, budget=budget, axis=axis)
                        ev_dual = evaluate_decision(
                            dec_dual,
                            eval_bundle,
                            axis=axis,
                            static_frontier=static_frontier,
                            n_boot=n_boot,
                            seed=seed,
                        )
                        axis_results.append(ev_dual)

                # Oracle 2-tier (1.5B -> 7B) and Oracle 3-tier (0.5B -> 1.5B -> 7B)
                oracle2 = OracleCascade.solve_2tier(
                    y_small=eval_bundle.models["1.5B"].strict_correct,
                    y_large=eval_bundle.models["7B"].strict_correct,
                    c_small_raw=eval_bundle.models["1.5B"].costs[axis],
                    c_large_raw=eval_bundle.models["7B"].costs[axis],
                    target_budget_x=budget,
                    cost_unit=eval_unit,
                )
                axis_results.append(
                    evaluate_decision(
                        oracle2,
                        eval_bundle,
                        axis=axis,
                        static_frontier=static_frontier,
                        n_boot=n_boot,
                        seed=seed,
                    )
                )

                oracle3 = OracleCascade.solve_3tier(
                    y_05=eval_bundle.models["0.5B"].strict_correct,
                    y_15=eval_bundle.models["1.5B"].strict_correct,
                    y_7b=eval_bundle.models["7B"].strict_correct,
                    c_05_raw=eval_bundle.models["0.5B"].costs[axis],
                    c_15_raw=eval_bundle.models["1.5B"].costs[axis],
                    c_7b_raw=eval_bundle.models["7B"].costs[axis],
                    target_budget_x=budget,
                    cost_unit=eval_unit,
                )
                axis_results.append(
                    evaluate_decision(
                        oracle3,
                        eval_bundle,
                        axis=axis,
                        static_frontier=static_frontier,
                        n_boot=n_boot,
                        seed=seed,
                    )
                )

            for row in axis_results:
                mix = row["static_frontier_mixture"]
                all_flat_rows.append(
                    {
                        "dataset": bench_name,
                        "fit_split": fit_split,
                        "axis": axis,
                        "method": row["method"],
                        "target_budget_x": row["target_budget_x"],
                        "feasible": row["feasible"],
                        "n_questions": row["n_questions"],
                        "realized_cost_x": row["realized_cost_x"],
                        "budget_error_x": row["budget_error_x"],
                        "realized_acc": row["realized_acc"],
                        "escalation_rate": row["escalation_rate"],
                        "static_frontier_acc_at_realized_cost": row["static_frontier_acc_at_realized_cost"],
                        "delta_pp": row["delta_pp"],
                        "ci95_low_pp": row["ci95_low_pp"],
                        "ci95_high_pp": row["ci95_high_pp"],
                        "significant_positive": row["significant_positive"],
                        "static_left": mix["left"],
                        "static_right": mix["right"],
                        "static_weight_right": mix["weight_right"],
                    }
                )

            axes_out[axis] = {
                "mean_7b_greedy_cost_raw": eval_bundle.cost_unit(axis),
                "static_reference_axis": eval_ref_axis,
                "static_frontier_vertices": [
                    {"name": v.name, "cost_x": v.mean_cost, "accuracy": v.mean_acc}
                    for v in static_frontier.vertices
                ],
                "results": axis_results,
            }

        benchmarks_out[bench_name] = {
            "fit_split": fit_split,
            "eval_split": eval_split,
            "n_fit": len(train_bundle.question_ids),
            "n_eval": len(eval_bundle.question_ids),
            "axes": axes_out,
        }

    summary = {
        "seed": seed,
        "bootstrap_samples": n_boot,
        "budgets": budgets,
        "axes": axes,
        "benchmarks": benchmarks_out,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ablation_summary.json"
    csv_path = output_dir / "ablation_summary.csv"
    md_path = output_dir / "ablation_report.md"

    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_flat_rows)
    md_path.write_text(_render_markdown_report(summary), encoding="utf-8")

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_ROUTING_CONFIG)
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    parser.add_argument("--axes", nargs="+", default=None)
    parser.add_argument("--benchmarks", nargs="+", default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--serving-benchmark", type=Path, default=None, help="Optional l4_benchmark.json to append measured USD axes")
    parser.add_argument("--pricing-tier", choices=["ondemand", "spot"], default=None)
    parser.add_argument("--no-math-verify", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_ablation(
        config_path=args.config,
        runs_dir=args.runs_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        models_config_path=args.models_config,
        axes_override=args.axes,
        bootstrap_override=args.bootstrap,
        benchmarks_override=args.benchmarks,
        use_math_verify=not args.no_math_verify,
        serving_benchmark_path=args.serving_benchmark,
        pricing_tier=args.pricing_tier,
    )
    n_benches = len(summary["benchmarks"])
    print(
        f"Offline routing ablation complete: {n_benches} benchmark(s), "
        f"axes={summary['axes']} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
