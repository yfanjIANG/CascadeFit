"""Paired bootstrap and Wilson confidence intervals for cascade evaluation."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

N_BOOT = 10_000


def _summary(estimate: float, samples: np.ndarray, alpha: float) -> dict[str, float]:
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "estimate": float(estimate),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "share_le_zero": float(np.mean(samples <= 0)),
    }


def _resample_indices(
    n: int,
    n_boot: int,
    rng: np.random.Generator,
    strata: Optional[np.ndarray] = None,
):
    """Yield resampled row index blocks, optionally stratified by group label."""
    chunk = 1000
    if strata is None:
        for start in range(0, n_boot, chunk):
            yield rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        return
    strata_arr = np.asarray(strata)
    groups = [np.flatnonzero(strata_arr == s) for s in np.unique(strata_arr)]
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        parts = [g[rng.integers(0, len(g), size=(b, len(g)))] for g in groups]
        yield np.concatenate(parts, axis=1)


def paired_diff(
    a,
    b,
    *,
    n_boot: int = N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for `mean(a) - mean(b)` evaluated on the same problems."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.concatenate(
        [d[idx].mean(axis=1) for idx in _resample_indices(len(d), n_boot, rng)]
    )
    return _summary(float(d.mean()), samples, alpha)


def bootstrap(
    stat_fn: Callable[..., float],
    data: dict[str, np.ndarray],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    strata=None,
) -> dict:
    """General bootstrap CI for `stat_fn(**resampled_data)` over aligned per-problem arrays."""
    arrays = {k: np.asarray(v) for k, v in data.items()}
    n = len(next(iter(arrays.values())))
    rng = np.random.default_rng(seed)
    samples_list: list[float] = []
    for idx_block in _resample_indices(n, n_boot, rng, strata=strata):
        for idx in idx_block:
            samples_list.append(stat_fn(**{k: v[idx] for k, v in arrays.items()}))
    samples = np.asarray(samples_list, dtype=float)
    estimate = float(stat_fn(**arrays))
    valid = samples[~np.isnan(samples)]
    return {
        **_summary(estimate, valid, alpha),
        "share_nan": float(np.mean(np.isnan(samples))),
        "samples": samples,
    }


def gap_difference(
    a,
    b,
    groups,
    *,
    hard: str,
    easy: str,
    n_boot: int = N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Stratified bootstrap CI for `[mean(a-b) on hard] - [mean(a-b) on easy]`."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    groups_arr = np.asarray(groups)
    keep = np.isin(groups_arr, [hard, easy])
    d, groups_arr = d[keep], groups_arr[keep]
    is_hard = groups_arr == hard
    estimate = float(d[is_hard].mean() - d[~is_hard].mean())

    rng = np.random.default_rng(seed)
    samples_parts: list[np.ndarray] = []
    for idx in _resample_indices(len(d), n_boot, rng, strata=groups_arr):
        dd, hh = d[idx], is_hard[idx]
        hard_mean = (dd * hh).sum(axis=1) / hh.sum(axis=1)
        easy_mean = (dd * ~hh).sum(axis=1) / (~hh).sum(axis=1)
        samples_parts.append(hard_mean - easy_mean)
    return _summary(estimate, np.concatenate(samples_parts), alpha)


def paired_bootstrap_diff(
    a,
    b,
    *,
    n_boot: int = N_BOOT,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | bool]:
    """Paired bootstrap difference formatted in both fractions and percentage points."""
    res = paired_diff(a, b, n_boot=n_boot, seed=seed, alpha=alpha)
    return {
        "delta": res["estimate"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "delta_pp": 100.0 * res["estimate"],
        "ci95_low_pp": 100.0 * res["ci_low"],
        "ci95_high_pp": 100.0 * res["ci_high"],
        "share_le_zero": res["share_le_zero"],
        "significant_positive": bool(res["ci_low"] > 0.0),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson confidence interval for proportion `k / n` (returned in [0, 1])."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return center - half, center + half
