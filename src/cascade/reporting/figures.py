"""Data-driven MLSys/ICML-grade Matplotlib figures (strictly headless Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "B0": "#222222",
    "B1_0.5b_sample4": "#E69F00",
    "B1_1.5b_sample4": "#CC79A7",
    "A1_naive_nll": "#56B4E9",
    "A2_local_uncertainty": "#D55E00",
    "A3_rescuability": "#009E73",
    "A4_cost_aware_2tier": "#0072B2",
    "A4_online_dual": "#1B9E77",
    "A5_cost_aware_3tier": "#6A3D9A",
    "Oracle_2tier": "#7F7F7F",
    "Oracle_3tier": "#A6A6A6",
}

METHOD_LABELS = {
    "B1_0.5b_sample4": "B1: 0.5B@4 Vote",
    "B1_1.5b_sample4": "B1: 1.5B@4 Vote",
    "A1_naive_nll": "A1: Naive NLL",
    "A2_local_uncertainty": "A2: Local Unc.",
    "A3_rescuability": "A3: Rescuability",
    "A4_cost_aware_2tier": "A4: Ours (Fixed)",
    "A4_online_dual": "A4: Ours (Online Dual)",
    "A5_cost_aware_3tier": "A5: Ours (3-Tier)",
    "Oracle_2tier": "Oracle (2-Tier)",
    "Oracle_3tier": "Oracle (3-Tier)",
}

BENCHMARK_TITLES = {
    "gsm8k_test": "GSM8K",
    "math500": "MATH-500",
    "gsm_symbolic": "GSM-Symbolic (OOD)",
}

AXIS_LABELS = {
    "flops_prefix_cached": "FLOPs\n(Prefix-Cached)",
    "kinetics_eflops": "Kinetics\neFLOPs",
    "measured_usd_two_stage": "L4 USD\n(Two-Stage)",
    "measured_usd_colocated": "L4 USD\n(VRAM cap)",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.color": "#999999",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _pick_closest_budget(available: list[float], target: float) -> float:
    return min(available, key=lambda b: abs(b - target))


def plot_pareto_frontiers(
    summary: dict[str, Any],
    figures_dir: Path,
    *,
    axis: str = "flops_prefix_cached",
) -> tuple[Path, Path]:
    """Fig 1: 1x3 Pareto cost-accuracy frontiers across GSM8K, MATH-500, and GSM-Symbolic."""
    _apply_pub_style()
    benches = summary["benchmarks"]
    preferred = [b for b in ("gsm8k_test", "math500", "gsm_symbolic") if b in benches]
    if not preferred:
        preferred = list(benches.keys())

    fig, axes = plt.subplots(1, len(preferred), figsize=(4.6 * len(preferred), 3.8), squeeze=False)
    plot_methods = [
        ("B1_0.5b_sample4", "s", 1.3, ":"),
        ("B1_1.5b_sample4", "D", 1.3, ":"),
        ("A1_naive_nll", "^", 1.4, "-."),
        ("A4_cost_aware_2tier", "o", 1.8, "--"),
        ("A4_online_dual", "*", 2.5, "-"),
        ("A5_cost_aware_3tier", "P", 1.7, "-"),
        ("Oracle_2tier", "None", 1.4, "--"),
    ]

    for ax, b_key in zip(axes[0], preferred):
        axis_map = benches[b_key]["axes"]
        use_axis = axis if axis in axis_map else next(iter(axis_map))
        a_data = axis_map[use_axis]

        # B0 static upper concave hull
        verts = sorted(a_data["static_frontier_vertices"], key=lambda v: v["cost_x"])
        vx = [v["cost_x"] for v in verts]
        vy = [100.0 * v["accuracy"] for v in verts]
        ax.plot(vx, vy, color=PALETTE["B0"], linestyle="--", linewidth=1.8, marker="x", markersize=5, label="B0: Static Frontier")

        rows = a_data["results"]
        for m_name, marker, lw, ls in plot_methods:
            m_rows = sorted(
                [r for r in rows if r["method"] == m_name and r["feasible"]],
                key=lambda r: r["realized_cost_x"],
            )
            if not m_rows:
                continue
            xs = [r["realized_cost_x"] for r in m_rows]
            ys = [100.0 * r["realized_acc"] for r in m_rows]
            color = PALETTE.get(m_name, "#444444")
            label = METHOD_LABELS.get(m_name, m_name)
            if m_name in ("A4_online_dual", "A4_cost_aware_2tier"):
                yerr_lo = [max(0.0, r["delta_pp"] - r["ci95_low_pp"]) for r in m_rows]
                yerr_hi = [max(0.0, r["ci95_high_pp"] - r["delta_pp"]) for r in m_rows]
                ms = 7.5 if m_name == "A4_online_dual" else 4.8
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[yerr_lo, yerr_hi],
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    marker=marker,
                    markersize=ms,
                    capsize=2.5,
                    alpha=0.95 if m_name == "A4_online_dual" else 0.78,
                    zorder=5 if m_name == "A4_online_dual" else 4,
                    label=label,
                )
            else:
                mk = None if marker == "None" else marker
                ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, marker=mk, markersize=4.5, label=label)

        ax.set_title(BENCHMARK_TITLES.get(b_key, b_key))
        ax.set_xlabel("Normalized Cost (× 7B Greedy FLOPs)")
        ax.set_xlim(left=0.0)
        ax.set_ylim(0.0, 102.0)

    axes[0][0].set_ylabel("Strict Accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    return _save_dual(fig, figures_dir, "fig1_pareto_frontiers")


def plot_ablation_waterfall(
    summary: dict[str, Any],
    figures_dir: Path,
    *,
    axis: str = "flops_prefix_cached",
    benchmark: str = "math500",
) -> tuple[Path, Path]:
    """Fig 2: Controlled ablation delta_pp vs cost-matched B0 at 0.50x and 0.75x."""
    _apply_pub_style()
    benches = summary["benchmarks"]
    b_key = benchmark if benchmark in benches else next(iter(benches))
    axis_map = benches[b_key]["axes"]
    use_axis = axis if axis in axis_map else next(iter(axis_map))
    rows = axis_map[use_axis]["results"]

    avail_budgets = sorted({float(r["target_budget_x"]) for r in rows})
    b_targets = sorted({_pick_closest_budget(avail_budgets, 0.50), _pick_closest_budget(avail_budgets, 0.75)})
    method_order = [
        "B1_0.5b_sample4",
        "B1_1.5b_sample4",
        "A1_naive_nll",
        "A2_local_uncertainty",
        "A3_rescuability",
        "A4_cost_aware_2tier",
        "A4_online_dual",
        "A5_cost_aware_3tier",
    ]

    fig, axes = plt.subplots(1, len(b_targets), figsize=(5.8 * len(b_targets), 4.2), sharey=True, squeeze=False)
    for ax, target_b in zip(axes[0], b_targets):
        sub = {
            r["method"]: r
            for r in rows
            if abs(float(r["target_budget_x"]) - target_b) < 1e-6 and r["feasible"]
        }
        present = [m for m in method_order if m in sub]
        xs = np.arange(len(present))
        deltas = [sub[m]["delta_pp"] for m in present]
        err_lo = [max(0.0, sub[m]["delta_pp"] - sub[m]["ci95_low_pp"]) for m in present]
        err_hi = [max(0.0, sub[m]["ci95_high_pp"] - sub[m]["delta_pp"]) for m in present]
        colors = [PALETTE.get(m, "#0072B2") for m in present]

        ax.axhline(0.0, color="#222222", linewidth=1.2, linestyle="-")
        bars = ax.bar(xs, deltas, color=colors, width=0.62, alpha=0.90, edgecolor="#222222", linewidth=0.6)
        ax.errorbar(xs, deltas, yerr=[err_lo, err_hi], fmt="none", ecolor="#111111", capsize=3.0, linewidth=1.1)
        for bar, d in zip(bars, deltas):
            va = "bottom" if d >= 0 else "top"
            offset = 0.6 if d >= 0 else -0.6
            ax.text(bar.get_x() + bar.get_width() / 2.0, d + offset, f"{d:+.1f}", ha="center", va=va, fontsize=7.8)

        ax.set_xticks(xs)
        ax.set_xticklabels([METHOD_LABELS.get(m, m).replace(": ", "\n") for m in present], rotation=20, ha="right")
        ax.set_title(f"{BENCHMARK_TITLES.get(b_key, b_key)} · Target {target_b:.2f}×")

    axes[0][0].set_ylabel("Gain vs. Realized-Cost B0 Frontier (pp)")
    fig.tight_layout()
    return _save_dual(fig, figures_dir, "fig2_ablation_waterfall")


def plot_difficulty_mechanism(
    summary: dict[str, Any],
    figures_dir: Path,
    *,
    axis: str = "flops_prefix_cached",
) -> tuple[Path, Path]:
    """Fig 3: MATH-500 L1-L5 escalation allocation (A2 vs A4) and 7B cost vs rescue rate."""
    _apply_pub_style()
    benches = summary["benchmarks"]
    b_key = "math500" if "math500" in benches else next(iter(benches))
    axis_map = benches[b_key]["axes"]
    use_axis = axis if axis in axis_map else next(iter(axis_map))
    rows = axis_map[use_axis]["results"]

    avail_budgets = sorted({float(r["target_budget_x"]) for r in rows})
    target_b = _pick_closest_budget(avail_budgets, 0.50)

    row_a2 = next(
        (r for r in rows if r["method"] == "A2_local_uncertainty" and abs(r["target_budget_x"] - target_b) < 1e-6),
        None,
    )
    row_a4 = next(
        (r for r in rows if r["method"] == "A4_cost_aware_2tier" and abs(r["target_budget_x"] - target_b) < 1e-6),
        None,
    )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    if row_a4 and "by_difficulty" in row_a4 and row_a2 and "by_difficulty" in row_a2:
        levels = list(row_a4["by_difficulty"].keys())
        xs = np.arange(len(levels))
        width = 0.36

        esc_a2 = [100.0 * row_a2["by_difficulty"][lv]["escalation_rate"] for lv in levels]
        esc_a4 = [100.0 * row_a4["by_difficulty"][lv]["escalation_rate"] for lv in levels]
        ax_left.bar(xs - width / 2, esc_a2, width=width, color=PALETTE["A2_local_uncertainty"], label="A2: Local Uncertainty")
        ax_left.bar(xs + width / 2, esc_a4, width=width, color=PALETTE["A4_cost_aware_2tier"], label="A4: Ours (Cost- & Rescue-Aware)")
        ax_left.set_xticks(xs)
        ax_left.set_xticklabels(levels)
        ax_left.set_ylabel("Escalation Rate (%)")
        ax_left.set_xlabel("MATH-500 Difficulty Level")
        ax_left.set_title(f"Escalation Allocation by Difficulty ({target_b:.2f}×)")
        ax_left.legend(frameon=False)

        c7_x = [row_a4["by_difficulty"][lv]["mean_7b_cost_x"] for lv in levels]
        rescue = [100.0 * row_a4["by_difficulty"][lv]["rescue_rate"] for lv in levels]
        ax_right.bar(xs, c7_x, width=0.52, color="#56B4E9", alpha=0.75, label="Mean 7B Cost (× avg)")
        ax_right.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
        ax_right.set_xticks(xs)
        ax_right.set_xticklabels(levels)
        ax_right.set_ylabel("Mean 7B Cost Multiplier (×)")
        ax_right.set_xlabel("MATH-500 Difficulty Level")
        ax_right.set_title("7B Cost Multiplier vs. Rescuability by Level")

        ax_twin = ax_right.twinx()
        ax_twin.spines["top"].set_visible(False)
        ax_twin.plot(xs, rescue, color=PALETTE["A2_local_uncertainty"], marker="o", linewidth=2.0, label="7B Rescue Rate (%)")
        ax_twin.set_ylabel("7B Rescue Rate (%)")
        ax_twin.set_ylim(0.0, 105.0)
        ax_twin.grid(False)

        h1, l1 = ax_right.get_legend_handles_labels()
        h2, l2 = ax_twin.get_legend_handles_labels()
        ax_right.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)
    else:
        ax_left.text(0.5, 0.5, "No difficulty labels available", ha="center", va="center")
        ax_right.text(0.5, 0.5, "No difficulty labels available", ha="center", va="center")

    fig.tight_layout()
    return _save_dual(fig, figures_dir, "fig3_difficulty_mechanism")


def plot_hardware_translation(
    summary: dict[str, Any],
    figures_dir: Path,
    *,
    serving_artifact: Optional[dict[str, Any]] = None,
    benchmark: str = "math500",
) -> tuple[Path, Path]:
    """Fig 4: 4-axis hardware translation (gracefully degrades to 2-axis FLOPs vs Kinetics)."""
    _apply_pub_style()
    benches = summary["benchmarks"]
    b_key = benchmark if benchmark in benches else next(iter(benches))
    axis_map = benches[b_key]["axes"]

    preferred_axes = [
        a
        for a in ("flops_prefix_cached", "kinetics_eflops", "measured_usd_two_stage", "measured_usd_colocated")
        if a in axis_map
    ]
    if not preferred_axes:
        preferred_axes = list(axis_map.keys())

    first_rows = axis_map[preferred_axes[0]]["results"]
    avail_budgets = sorted({float(r["target_budget_x"]) for r in first_rows})
    target_b = _pick_closest_budget(avail_budgets, 0.50)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # Left panel: A4 (Online Dual), A4 (Fixed), and A5 delta_pp across all available cost axes
    xs = np.arange(len(preferred_axes))
    panel_methods = ["A4_online_dual", "A4_cost_aware_2tier", "A5_cost_aware_3tier"]
    present_methods = [
        m
        for m in panel_methods
        if any(r["method"] == m for r in first_rows)
    ]
    if not present_methods:
        present_methods = ["A4_cost_aware_2tier", "A5_cost_aware_3tier"]
    width = 0.72 / max(1, len(present_methods))
    offsets = [(i - (len(present_methods) - 1) / 2.0) * width for i in range(len(present_methods))]

    for offset, m_name in zip(offsets, present_methods):
        deltas, lo_err, hi_err, feas_flags = [], [], [], []
        for ax_name in preferred_axes:
            row = next(
                (
                    r
                    for r in axis_map[ax_name]["results"]
                    if r["method"] == m_name and abs(r["target_budget_x"] - target_b) < 1e-6
                ),
                None,
            )
            if row is None:
                deltas.append(0.0)
                lo_err.append(0.0)
                hi_err.append(0.0)
                feas_flags.append(True)
            else:
                deltas.append(row["delta_pp"])
                lo_err.append(max(0.0, row["delta_pp"] - row["ci95_low_pp"]))
                hi_err.append(max(0.0, row["ci95_high_pp"] - row["delta_pp"]))
                feas_flags.append(bool(row["feasible"]))
        bars = ax_left.bar(
            xs + offset,
            deltas,
            width=width,
            color=PALETTE.get(m_name, "#0072B2"),
            label=METHOD_LABELS.get(m_name, m_name),
            alpha=0.92 if m_name == "A4_online_dual" else 0.80,
            edgecolor="#222222",
            linewidth=0.8 if m_name == "A4_online_dual" else 0.5,
        )
        for bar, is_f in zip(bars, feas_flags):
            if not is_f:
                bar.set_hatch("//")
                bar.set_alpha(0.60)
        ax_left.errorbar(
            xs + offset,
            deltas,
            yerr=[lo_err, hi_err],
            fmt="none",
            ecolor="#111111",
            capsize=2.5,
            linewidth=0.95,
        )
    ax_left.axhline(0.0, color="#222222", linewidth=1.1)
    ax_left.set_xticks(xs)
    ax_left.set_xticklabels([AXIS_LABELS.get(a, a) for a in preferred_axes])
    ax_left.set_ylabel("Gain vs. Fair Exclusive B0 (pp)")
    ax_left.set_title(f"{BENCHMARK_TITLES.get(b_key, b_key)} 4-Axis Translation (Target {target_b:.2f}×; hatched = infeasible)")
    ax_left.legend(frameon=False, fontsize=7.8)

    # Right panel: Two-Stage vs Co-located VRAM throughput if serving artifact is available;
    # otherwise realized cost shift across available analytical axes.
    coloc = serving_artifact.get("colocation_summary", {}) if serving_artifact else {}
    greedy_cells = [k for k in ("0.5B_greedy", "1.5B_greedy", "7B_greedy") if k in coloc]
    if greedy_cells:
        gx = np.arange(len(greedy_cells))
        ts_tps = [coloc[k]["two_stage_out_tok_per_s"] for k in greedy_cells]
        co_tps = [coloc[k]["colocated_out_tok_per_s"] for k in greedy_cells]
        drops = [coloc[k]["throughput_drop_pct"] for k in greedy_cells]
        usd_mults = [
            coloc[k]["colocated_usd_per_question"] / coloc[k]["two_stage_usd_per_question"]
            for k in greedy_cells
        ]
        ax_right.bar(gx - 0.18, ts_tps, width=0.34, color="#0072B2", label="Two-Stage Batched (90% VRAM)")
        ax_right.bar(gx + 0.18, co_tps, width=0.34, color="#D55E00", label="VRAM cap")
        for idx, (co_val, drop, mult) in enumerate(zip(co_tps, drops, usd_mults)):
            ax_right.text(
                idx + 0.18,
                co_val + max(ts_tps) * 0.02,
                f"-{drop:.1f}%\n({mult:.2f}× $)",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#B22222",
            )
        ax_right.set_xticks(gx)
        ax_right.set_xticklabels([k.replace("_greedy", " Greedy") for k in greedy_cells])
        ax_right.set_ylim(0.0, max(ts_tps) * 1.18)
        ax_right.set_ylabel("Steady-State Output Throughput (tok/s)")
        conc = serving_artifact["metadata"]["serving_concurrency"]
        ax_right.set_title(f"NVIDIA L4 Iso-Concurrency (C={conc}) VRAM limits")
        ax_right.legend(frameon=False, fontsize=8.0)
    else:
        for offset, m_name in ((-width / 2, "A4_cost_aware_2tier"), (width / 2, "A5_cost_aware_3tier")):
            rcosts = []
            for ax_name in preferred_axes:
                row = next(
                    (
                        r
                        for r in axis_map[ax_name]["results"]
                        if r["method"] == m_name and abs(r["target_budget_x"] - target_b) < 1e-6
                    ),
                    None,
                )
                rcosts.append(row["realized_cost_x"] if row else 0.0)
            ax_right.bar(xs + offset, rcosts, width=width, color=PALETTE[m_name], label=METHOD_LABELS[m_name])
        ax_right.axhline(target_b, color="#222222", linestyle="--", linewidth=1.1, label=f"Target ({target_b:.2f}×)")
        ax_right.set_xticks(xs)
        ax_right.set_xticklabels([AXIS_LABELS.get(a, a) for a in preferred_axes])
        ax_right.set_ylabel("Realized Cost (× 7B Greedy)")
        ax_right.set_title("Realized Cost Translation (FLOPs vs. Kinetics)")
        ax_right.legend(frameon=False)

    fig.tight_layout()
    return _save_dual(fig, figures_dir, "fig4_hardware_translation")


def build_all_figures(
    summary: dict[str, Any],
    figures_dir: Path,
    *,
    serving_artifact: Optional[dict[str, Any]] = None,
) -> dict[str, tuple[Path, Path]]:
    """Generate all 4 publication-grade figures (300 DPI PNG + vector PDF)."""
    return {
        "fig1_pareto_frontiers": plot_pareto_frontiers(summary, figures_dir),
        "fig2_ablation_waterfall": plot_ablation_waterfall(summary, figures_dir),
        "fig3_difficulty_mechanism": plot_difficulty_mechanism(summary, figures_dir),
        "fig4_hardware_translation": plot_hardware_translation(
            summary, figures_dir, serving_artifact=serving_artifact
        ),
    }
