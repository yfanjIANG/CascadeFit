"""Single-pass, zero-leakage feature extraction from GenerationRecord and compressed traces."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..eval.extraction import last_boxed
from ..inference.logprobs import window_stats
from ..schemas import GenerationRecord, GradeRecord

NAIVE_FEATURES = ("mean_logprob",)

LOCAL_RICH_FEATURES = (
    "bottom10_window_conf",
    "min_window_conf",
    "tail32_mean_logprob",
    "mean_logprob",
    "p05_logprob",
    "mean_entropy",
    "p90_entropy",
    "mean_margin",
    "p10_margin",
    "log1p_completion_tokens",
    "is_truncated",
    "has_boxed",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "naive": NAIVE_FEATURES,
    "local_rich": LOCAL_RICH_FEATURES,
}


def recompute_window_features_from_traces(
    traces: Sequence[dict[str, Any]],
    window_size: int,
) -> dict[tuple[str, int], dict[str, float]]:
    """Recompute sliding-window confidence features offline from `traces.jsonl.gz`.

    Allows zero-GPU sensitivity studies across window sizes (e.g., w in {16, 32, 64}).
    """
    if type(window_size) is not int or window_size <= 0:
        raise ValueError(f"window_size must be a positive int, got {window_size!r}")

    overrides: dict[tuple[str, int], dict[str, float]] = {}
    for rec in traces:
        qid = str(rec["question_id"])
        sidx = int(rec["sample_idx"])
        # read_traces_gz already validated all three fields. Only chosen LP
        # enters these features, so skip TokenSignal objects and unrelated stats.
        tokens = rec["tokens"]
        lps = np.fromiter((t[0] for t in tokens), dtype=np.float64, count=len(tokens))
        bottom, minimum, tail = window_stats(lps, window_size)
        overrides[(qid, sidx)] = {
            "bottom10_window_conf": bottom,
            "min_window_conf": minimum,
            "tail32_mean_logprob": tail,
        }
    return overrides


def extract_single_pass_features(
    generation: GenerationRecord,
    grade: Optional[GradeRecord] = None,
    *,
    feature_set: str = "local_rich",
    window_override: Optional[dict[str, float]] = None,
) -> np.ndarray:
    """Extract a single-pass routing feature vector without touching any gold/label field.

    Note: `grade` is accepted for API ergonomics only; `has_boxed` and `is_truncated`
    are derived purely from `generation.raw_text` and `generation.finish_reason` (or
    `grade.extraction_method` which never depends on gold) to enforce zero label leakage.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; expected {sorted(FEATURE_SETS)}")
    if generation.logprob_stats is None:
        raise ValueError(
            f"GenerationRecord ({generation.question_id}, sample={generation.sample_idx}) "
            "has logprob_stats=None; single-pass routing requires logprobs."
        )

    lp = generation.logprob_stats
    bottom10 = (
        float(window_override["bottom10_window_conf"])
        if window_override and "bottom10_window_conf" in window_override
        else lp.bottom10_window_conf
    )
    min_win = (
        float(window_override["min_window_conf"])
        if window_override and "min_window_conf" in window_override
        else lp.min_window_conf
    )
    tail32 = (
        float(window_override["tail32_mean_logprob"])
        if window_override and "tail32_mean_logprob" in window_override
        else lp.tail32_mean_logprob
    )

    if feature_set == "naive":
        return np.array([lp.mean_logprob], dtype=np.float64)

    is_truncated = 1.0 if generation.finish_reason == "length" else 0.0
    if grade is not None:
        has_boxed = 1.0 if grade.extraction_method == "boxed" else 0.0
    else:
        has_boxed = 1.0 if last_boxed(generation.raw_text) is not None else 0.0

    return np.array(
        [
            bottom10,
            min_win,
            tail32,
            lp.mean_logprob,
            lp.p05_logprob,
            lp.mean_entropy,
            lp.p90_entropy,
            lp.mean_margin,
            lp.p10_margin,
            math.log1p(generation.completion_tokens),
            is_truncated,
            has_boxed,
        ],
        dtype=np.float64,
    )


def build_feature_matrix(
    generations: Sequence[GenerationRecord],
    grades: Optional[Sequence[GradeRecord]] = None,
    *,
    feature_set: str = "local_rich",
    window_overrides: Optional[dict[tuple[str, int], dict[str, float]]] = None,
) -> np.ndarray:
    """Build `(N, D)` feature matrix aligned to `generations`."""
    if not generations:
        raise ValueError("generations must be non-empty")
    if grades is not None and len(grades) != len(generations):
        raise ValueError("grades and generations must have equal length")

    rows: list[np.ndarray] = []
    for idx, gen in enumerate(generations):
        g = grades[idx] if grades is not None else None
        ovr = window_overrides.get((gen.question_id, gen.sample_idx)) if window_overrides else None
        rows.append(
            extract_single_pass_features(
                gen,
                g,
                feature_set=feature_set,
                window_override=ovr,
            )
        )
    return np.vstack(rows)
