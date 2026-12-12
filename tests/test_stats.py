"""Unit tests for paired bootstrap, stratified gap CIs, and Wilson intervals."""

from __future__ import annotations

import numpy as np
import pytest

from cascade.routing.stats import bootstrap, gap_difference, paired_diff, wilson_ci


def test_paired_diff_identical_methods():
    a = np.random.default_rng(0).random(300) < 0.6
    r = paired_diff(a, a, n_boot=2000, seed=17)
    assert r["estimate"] == 0.0
    assert r["ci_low"] == 0.0
    assert r["ci_high"] == 0.0


def test_paired_diff_detects_real_gap_and_is_deterministic():
    rng = np.random.default_rng(1)
    b = rng.random(500) < 0.5
    a = b | (rng.random(500) < 0.3)
    r1 = paired_diff(a, b, n_boot=4000, seed=17)
    r2 = paired_diff(a, b, n_boot=4000, seed=17)
    assert r1 == r2
    assert r1["ci_low"] > 0.0
    assert r1["estimate"] == pytest.approx(float(a.mean() - b.mean()), abs=1e-12)


def test_gap_difference_known_answer():
    a = np.ones(200)
    b = np.r_[np.zeros(100), np.ones(100)]
    groups = np.array(["L4-5"] * 100 + ["L1-2"] * 100)
    r = gap_difference(a, b, groups, hard="L4-5", easy="L1-2", n_boot=500, seed=17)
    assert r["estimate"] == 1.0
    assert r["ci_low"] == 1.0
    assert r["ci_high"] == 1.0


def test_general_bootstrap_mean():
    x = np.arange(100, dtype=float)
    r = bootstrap(lambda v: float(v.mean()), {"v": x}, n_boot=500, seed=17)
    assert r["estimate"] == pytest.approx(49.5, abs=1e-12)
    assert r["ci_low"] < r["estimate"] < r["ci_high"]
    assert r["share_nan"] == 0.0


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(384, 500)
    assert 0.72 < lo < 0.768 < hi < 0.81
    lo_edge, hi_edge = wilson_ci(0, 100)
    assert lo_edge >= 0.0 and hi_edge > 0.0
