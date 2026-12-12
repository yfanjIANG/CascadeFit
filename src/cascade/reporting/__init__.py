"""Publication-grade figure generation and automated Markdown table builders."""

from __future__ import annotations

from .figures import (
    build_all_figures,
    plot_ablation_waterfall,
    plot_difficulty_mechanism,
    plot_hardware_translation,
    plot_pareto_frontiers,
)

__all__ = [
    "build_all_figures",
    "plot_ablation_waterfall",
    "plot_difficulty_mechanism",
    "plot_hardware_translation",
    "plot_pareto_frontiers",
]
