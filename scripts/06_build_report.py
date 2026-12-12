#!/usr/bin/env python3
"""Stage 6: Generate all 4 publication figures (PNG+PDF) and 5 Markdown report tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from cascade.accounting.serving import load_serving_benchmark
from cascade.reporting.figures import BENCHMARK_TITLES, METHOD_LABELS, build_all_figures


def _sig_mark(row: dict[str, Any]) -> str:
    return "*" if row.get("significant_positive") else ""


def _pick_budget(budgets: list[float], target: float) -> float:
    return min(budgets, key=lambda b: abs(b - target))


def _budget_err(row: dict[str, Any]) -> float:
    if "budget_error_x" in row:
        return float(row["budget_error_x"])
    return float(row["realized_cost_x"]) - float(row["target_budget_x"])


def render_tables_markdown(
    summary: dict[str, Any],
    serving_artifact: Optional[dict[str, Any]] = None,
) -> str:
    """Render 5 publication-ready Markdown tables strictly from verified JSON artifacts."""
    avail_axes = list(summary["axes"])
    lines: list[str] = [
        "# Publication Results Tables",
        "",
        f"> Generated strictly from verified offline evaluation artifacts "
        f"(seed={summary['seed']}, paired bootstrap={summary['bootstrap_samples']}, axes={', '.join(avail_axes)}). "
        f"`*` denotes 95% paired bootstrap CI strictly above `0.00 pp` against fair exclusive realized-cost `B0`.",
        "",
    ]

    budgets = [float(b) for b in summary["budgets"]]
    b50 = _pick_budget(budgets, 0.50)
    b75 = _pick_budget(budgets, 0.75)
    bench_order = [b for b in ("gsm8k_test", "math500", "gsm_symbolic") if b in summary["benchmarks"]]
    for b in summary["benchmarks"]:
        if b not in bench_order:
            bench_order.append(b)

    # -----------------------------------------------------------------------
    # Table 1: Main 3-Benchmark x 4-Axis Pareto Results (0.50x & 0.75x)
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "## Table 1. Main Cost–Accuracy Pareto Comparison (All Benchmarks × All Evaluated Cost Axes)",
            "",
            "> USD axes estimate costs from output tokens and isolated throughput. The capped runs model VRAM limits only. They do not measure concurrent model interference or live request latency.",
            "",
            "> Under `measured_usd_colocated`, `1.0×` and `B0` use fair exclusive `two_stage_batched` single-model USD.",
            "",
        ]
    )
    t1_methods = [
        "B1_0.5b_sample4",
        "B1_1.5b_sample4",
        "A1_naive_nll",
        "A4_cost_aware_2tier",
        "A4_online_dual",
        "A5_cost_aware_3tier",
        "Oracle_2tier",
    ]
    for ax_name in avail_axes:
        lines.extend(
            [
                f"### 1.{avail_axes.index(ax_name) + 1} Cost Axis: `{ax_name}`",
                "",
                "| Benchmark | Target | Method | Feasible | Realized Cost | Budget Err | Acc (%) | B0 @ Realized (%) | Delta (pp) [95% CI] | Esc (%) |",
                "|---|---:|---|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        for b_key in bench_order:
            b_axes = summary["benchmarks"][b_key]["axes"]
            if ax_name not in b_axes:
                continue
            rows = b_axes[ax_name]["results"]
            for target_b in sorted({b50, b75}):
                by_m = {
                    r["method"]: r for r in rows if abs(float(r["target_budget_x"]) - target_b) < 1e-6
                }
                for m in t1_methods:
                    r = by_m.get(m)
                    if r is None:
                        continue
                    delta_str = f"{r['delta_pp']:+.2f}{_sig_mark(r)} [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]"
                    lines.append(
                        f"| {BENCHMARK_TITLES.get(b_key, b_key)} | {target_b:.2f}× | "
                        f"{METHOD_LABELS.get(m, m)} | {'yes' if r['feasible'] else 'no'} | "
                        f"{r['realized_cost_x']:.3f}× | {_budget_err(r):+.3f}× | "
                        f"{100 * r['realized_acc']:.2f} | {100 * r['static_frontier_acc_at_realized_cost']:.2f} | "
                        f"{delta_str} | {100 * r['escalation_rate']:.1f} |"
                    )
        lines.append("")

    # -----------------------------------------------------------------------
    # Table 2: Controlled Ablation Ladder on GSM8K & MATH-500
    # -----------------------------------------------------------------------
    ab_order = [
        "B1_0.5b_sample4",
        "B1_1.5b_sample4",
        "A1_naive_nll",
        "A2_local_uncertainty",
        "A3_rescuability",
        "A4_cost_aware_2tier",
        "A4_online_dual",
        "A5_cost_aware_3tier",
        "Oracle_2tier",
        "Oracle_3tier",
    ]
    ab_benches = [b for b in ("gsm8k_test", "math500") if b in summary["benchmarks"]]
    if not ab_benches:
        ab_benches = [bench_order[0]]
    ab_axis_choices = [a for a in ("flops_prefix_cached", "measured_usd_two_stage") if a in avail_axes]
    if not ab_axis_choices:
        ab_axis_choices = [avail_axes[0]]

    lines.extend(
        [
            f"## Table 2. Controlled Ablation Ladder (GSM8K & MATH-500, Target {b50:.2f}×)",
            "",
        ]
    )
    for b_key in ab_benches:
        b_axes = summary["benchmarks"][b_key]["axes"]
        for ax_key in ab_axis_choices:
            if ax_key not in b_axes:
                continue
            lines.extend(
                [
                    f"### {BENCHMARK_TITLES.get(b_key, b_key)} — `{ax_key}` (Target {b50:.2f}×)",
                    "",
                    "| Method | Feasible | Realized Cost | Budget Err | Acc (%) | B0 @ Realized (%) | Delta (pp) | 95% CI (pp) | Esc (%) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            by_m50 = {
                r["method"]: r
                for r in b_axes[ax_key]["results"]
                if abs(float(r["target_budget_x"]) - b50) < 1e-6
            }
            for m in ab_order:
                r = by_m50.get(m)
                if r is None:
                    continue
                lines.append(
                    f"| {METHOD_LABELS.get(m, m)} | {'yes' if r['feasible'] else 'no'} | "
                    f"{r['realized_cost_x']:.3f}× | {_budget_err(r):+.3f}× | "
                    f"{100 * r['realized_acc']:.2f} | {100 * r['static_frontier_acc_at_realized_cost']:.2f} | "
                    f"{r['delta_pp']:+.2f}{_sig_mark(r)} | [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}] | "
                    f"{100 * r['escalation_rate']:.1f} |"
                )
            lines.append("")

    # -----------------------------------------------------------------------
    # Table 3: Fixed Threshold vs Zero-Label Online Dual Control Convergence
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "## Table 3. Fixed Threshold (`A4_fixed`) vs. Zero-Label Online Dual Control (`A4_online_dual`) & 5-Permutation Robustness",
            "",
            "| Benchmark | Axis | Target | Fixed Cost (Err) | Fixed Delta [95% CI] | Dual Cost (Err) | Dual Delta [95% CI] | 5-Perm Cost ± SD | 5-Perm Acc ± SD (%) |",
            "|---|---|---:|---|---|---|---|---|---|",
        ]
    )
    for b_key in bench_order:
        b_axes = summary["benchmarks"][b_key]["axes"]
        for ax_name in avail_axes:
            if ax_name not in b_axes:
                continue
            rows = b_axes[ax_name]["results"]
            for target_b in sorted({b50, b75}):
                r_fix = next(
                    (
                        r
                        for r in rows
                        if r["method"] == "A4_cost_aware_2tier" and abs(float(r["target_budget_x"]) - target_b) < 1e-6
                    ),
                    None,
                )
                r_dua = next(
                    (
                        r
                        for r in rows
                        if r["method"] == "A4_online_dual" and abs(float(r["target_budget_x"]) - target_b) < 1e-6
                    ),
                    None,
                )
                if r_fix is None or r_dua is None:
                    continue
                pr = (r_dua.get("stage_details") or {}).get("permutation_robustness")
                perm_cost_str = (
                    f"{pr['mean_realized_cost_x']:.3f}× ± {pr['std_realized_cost_x']:.3f}×"
                    if pr
                    else "-"
                )
                perm_acc_str = (
                    f"{100 * pr['mean_acc']:.2f} ± {100 * pr['std_acc']:.2f}"
                    if pr
                    else "-"
                )
                feas_tag = "" if r_dua["feasible"] else " (infeas)"
                lines.append(
                    f"| {BENCHMARK_TITLES.get(b_key, b_key)} | `{ax_name}` | {target_b:.2f}× | "
                    f"{r_fix['realized_cost_x']:.3f}× ({_budget_err(r_fix):+.3f}×) | "
                    f"{r_fix['delta_pp']:+.2f}{_sig_mark(r_fix)} [{r_fix['ci95_low_pp']:+.2f}, {r_fix['ci95_high_pp']:+.2f}] | "
                    f"{r_dua['realized_cost_x']:.3f}× ({_budget_err(r_dua):+.3f}×){feas_tag} | "
                    f"{r_dua['delta_pp']:+.2f}{_sig_mark(r_dua)} [{r_dua['ci95_low_pp']:+.2f}, {r_dua['ci95_high_pp']:+.2f}] | "
                    f"{perm_cost_str} | {perm_acc_str} |"
                )
    lines.append("")

    # -----------------------------------------------------------------------
    # Table 4: MATH-500 Difficulty-Stratified Mechanism (A2 vs A4_fixed vs A4_online_dual)
    # -----------------------------------------------------------------------
    math_key = "math500" if "math500" in summary["benchmarks"] else bench_order[0]
    math_axes = summary["benchmarks"][math_key]["axes"]
    math_ax = "flops_prefix_cached" if "flops_prefix_cached" in math_axes else next(iter(math_axes))
    math_by_m50 = {
        r["method"]: r
        for r in math_axes[math_ax]["results"]
        if abs(float(r["target_budget_x"]) - b50) < 1e-6
    }
    lines.extend(
        [
            f"## Table 4. Difficulty-Stratified Mechanism on {BENCHMARK_TITLES.get(math_key, math_key)} (`{math_ax}`, Target {b50:.2f}×)",
            "",
        ]
    )
    r_a2 = math_by_m50.get("A2_local_uncertainty")
    r_a4 = math_by_m50.get("A4_cost_aware_2tier")
    r_dual = math_by_m50.get("A4_online_dual")
    if r_a2 and r_a4 and "by_difficulty" in r_a2 and "by_difficulty" in r_a4:
        has_dual = bool(r_dual and "by_difficulty" in r_dual)
        if has_dual:
            lines.extend(
                [
                    "| Level | N | A2 Esc (%) | A4 Fixed Esc (%) | A4 Dual Esc (%) | A2 Acc (%) | A4 Dual Acc (%) | A4 Dual Delta vs B0 (pp) | A4 Dual Rescue (%) | Mean 7B Cost |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for lv in r_a4["by_difficulty"]:
                d2 = r_a2["by_difficulty"][lv]
                d4 = r_a4["by_difficulty"][lv]
                dd = r_dual["by_difficulty"][lv]
                lines.append(
                    f"| {lv} | {dd['n']} | {100 * d2['escalation_rate']:.1f} | "
                    f"{100 * d4['escalation_rate']:.1f} | {100 * dd['escalation_rate']:.1f} | "
                    f"{100 * d2['policy_acc']:.1f} | {100 * dd['policy_acc']:.1f} | "
                    f"{dd['delta_pp']:+.2f} | {100 * dd['rescue_rate']:.1f} | {dd['mean_7b_cost_x']:.3f}× |"
                )
        else:
            lines.extend(
                [
                    "| Level | N | A2 Esc (%) | A4 Esc (%) | A2 Acc (%) | A4 Acc (%) | A4 Delta vs B0 (pp) | A4 Rescue (%) | Mean 7B Cost |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for lv in r_a4["by_difficulty"]:
                d2 = r_a2["by_difficulty"][lv]
                d4 = r_a4["by_difficulty"][lv]
                lines.append(
                    f"| {lv} | {d4['n']} | {100 * d2['escalation_rate']:.1f} | {100 * d4['escalation_rate']:.1f} | "
                    f"{100 * d2['policy_acc']:.1f} | {100 * d4['policy_acc']:.1f} | "
                    f"{d4['delta_pp']:+.2f} | {100 * d4['rescue_rate']:.1f} | {d4['mean_7b_cost_x']:.3f}× |"
                )
    else:
        lines.append("_Difficulty labels not present for the selected benchmark._")
    lines.append("")

    # -----------------------------------------------------------------------
    # Table 5: NVIDIA L4 Iso-Concurrency Serving, Per-Question USD & Co-location Tax
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "## Table 5. NVIDIA L4 Iso-Concurrency Serving Benchmark & VRAM Budget Comparison",
            "",
        ]
    )
    if serving_artifact is not None:
        meta = serving_artifact["metadata"]
        cell_notes = meta.get("cell_notes") or {}
        spot_ratio = float(meta["hourly_usd_spot"]) / float(meta["hourly_usd_ondemand"])
        lines.extend(
            [
                f"### 5a. Per-Cell Steady-State L4 Measurements (`{meta['gpu_name']}`, `{meta['machine_type']}`, `C={meta['serving_concurrency']}`, `${meta['hourly_usd_ondemand']:.2f}/hr` OD / `${meta['hourly_usd_spot']:.2f}/hr` Spot)",
                "",
                "| Regime | Model | Mode | VRAM Util | Repeats (n) | `enforce_eager` | Cold Load (s) | Steady Time (s) | Out tok/s (mean ± sd) | USD/q (OD) | USD/q (Spot) | Fallback Level |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        repeat_counts: list[int] = []
        for r in serving_artifact.get("results", []):
            cid = f"{r['regime']}/{r['model_key']}/{r['decode_mode']}"
            note = cell_notes.get(cid, {})
            n_rep = len(r.get("steady_state_s_runs", []))
            repeat_counts.append(n_rep)
            eager_str = "true" if note.get("enforce_eager") else "false"
            lvl_str = str(note.get("level", "default"))
            usd_q = float(r["usd_per_question_mean"])
            lines.append(
                f"| `{r['regime']}` | {r['model_key']} | {r['decode_mode']} | "
                f"{float(r['gpu_memory_utilization']):.2f} | {n_rep} | `{eager_str}` | "
                f"{float(r['cold_load_s']):.1f} | {float(r['steady_state_s_mean']):.2f} ± {float(r['steady_state_s_std']):.2f} | "
                f"{float(r['out_tok_per_s_mean']):.1f} ± {float(r['out_tok_per_s_std']):.1f} | "
                f"${usd_q:.6f} | ${usd_q * spot_ratio:.6f} | `{lvl_str}` |"
            )
        lines.append("")
        if repeat_counts and min(repeat_counts) < int(meta.get("repeats", 3)):
            lines.append(
                f"> **Note**: At least one cell ran fewer than {meta.get('repeats', 3)} repeats "
                f"(observed `n` per cell shown above)."
            )
        else:
            lines.append(
                f"> **Note**: All {len(repeat_counts)} measured cells completed full `n={meta.get('repeats', 3)}` steady-state repeats "
                "(cold load excluded). The fallback column records the execution mode for each cell."
            )
        lines.append("")

        coloc_summary = serving_artifact.get("colocation_summary", {})
        if coloc_summary:
            lines.extend(
                [
                    "### 5b. Asymmetric VRAM Budget Comparison (`colocated_vram` vs. `two_stage_batched`)",
                    "",
                    "| Cell | Two-Stage (tok/s) | Capped (tok/s) | Throughput Drop (%) | Two-Stage USD/q | Capped USD/q | USD/q Multiplier | USD/q change (%) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for cell_key, info in coloc_summary.items():
                mult = float(info["colocated_usd_per_question"]) / float(info["two_stage_usd_per_question"])
                lines.append(
                    f"| `{cell_key}` | {info['two_stage_out_tok_per_s']:.1f} | "
                    f"{info['colocated_out_tok_per_s']:.1f} | "
                    f"{-info['throughput_drop_pct']:+.2f}% | "
                    f"${info['two_stage_usd_per_question']:.6f} | "
                    f"${info['colocated_usd_per_question']:.6f} | "
                    f"{mult:.2f}× | {info['usd_per_question_increase_pct']:+.2f}% |"
                )
            lines.append("")
    else:
        lines.append("_L4 serving benchmark not supplied; tables show analytical FLOPs and Kinetics axes only._")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_report(
    *,
    eval_dir: Path = Path("artifacts/eval"),
    serving_benchmark: Optional[Path] = None,
    output_dir: Path = Path("results"),
) -> dict[str, Any]:
    summary_path = eval_dir / "ablation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing ablation_summary.json at {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    serving_dict: Optional[dict[str, Any]] = None
    if serving_benchmark is not None:
        serving_dict = load_serving_benchmark(serving_benchmark).to_dict()

    figures_dir = output_dir / "figures"
    fig_paths = build_all_figures(summary, figures_dir, serving_artifact=serving_dict)

    output_dir.mkdir(parents=True, exist_ok=True)
    tables_path = output_dir / "tables.md"
    tables_path.write_text(render_tables_markdown(summary, serving_artifact=serving_dict), encoding="utf-8")

    return {
        "figures": {k: [str(p) for p in pair] for k, pair in fig_paths.items()},
        "tables_path": str(tables_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--serving-benchmark", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = build_report(
        eval_dir=args.eval_dir,
        serving_benchmark=args.serving_benchmark,
        output_dir=args.output_dir,
    )
    print(f"Generated 4 publication figures -> {args.output_dir / 'figures'}")
    print(f"Generated 5 Markdown tables -> {out['tables_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
