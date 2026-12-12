"""Regression checks independent of local evaluation artifacts."""

import math
import numpy as np
import pytest

from cascade.accounting.flops import get_non_embedding_params
from cascade.routing.features import recompute_window_features_from_traces


@pytest.mark.parametrize("window", [1, 16, 32, 64])
def test_window_replay_matches_reference(window):
    rng = np.random.default_rng(42)
    for n in (0, 1, 31, 32, 33, 99, 2048):
        lp = rng.uniform(-10, 0, n)
        tokens = [[x, 0.1, 0.3] for x in lp]
        actual = recompute_window_features_from_traces(
            [dict(question_id="q", sample_idx=1, tokens=tokens)], window
        )[("q", 1)]
        if n:
            w = min(n, window)
            sums = np.cumsum(np.r_[0.0, lp])
            means = np.sort((sums[w:] - sums[:-w]) / w)
            expected = [
                means[: math.ceil(len(means) * 0.1)].mean(),
                means[0],
                lp[-32:].mean(),
            ]
        else:
            expected = [0.0, 0.0, 0.0]
        assert [
            actual[k]
            for k in ["bottom10_window_conf", "min_window_conf", "tail32_mean_logprob"]
        ] == expected


def test_parameter_cache_same_path_change(tmp_path):
    path = tmp_path / "models.yaml"
    for value in [12, 34, 12]:
        path.write_text(
            "hardware: {}\nmodels:\n  tiny:\n    non_embedding_params: " + str(value)
        )
        assert get_non_embedding_params("tiny", config_path=path) == value


def load_script(filename):
    import runpy
    from pathlib import Path

    return runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts" / filename)
    )


def test_nonstationary_streams_share_questions():
    study = load_script("08_review.py")
    orders = study["orders"](np.arange(101), 202701)
    for order in orders.values():
        np.testing.assert_array_equal(np.sort(order), np.arange(101))
    assert set(orders["up"][:26]) == set(range(26))
    assert set(orders["down"][:25]) == set(range(76, 101))


def test_probe_plan_does_not_start_workers(monkeypatch):
    import sys
    import subprocess

    probe = load_script("10_l4_probe.py")

    def fail(*args, **kwargs):
        pytest.fail("Dry run started a process")

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(sys, "argv", ["probe"])
    rows = [dict(question_id=i) for i in range(72)]
    monkeypatch.setitem(
        probe["main"].__globals__, "cohort", lambda: (rows[:8], rows[8:])
    )
    probe["main"]()


def test_serial_only_calls_large_when_requested(monkeypatch):
    from types import SimpleNamespace
    from cascade.routing.controller import OnlineDualConfig

    serial = load_script("11_cascade.py")["serial"]
    monkeypatch.setitem(
        serial.__globals__,
        "extract_single_pass_features",
        lambda rec, window_override: np.array([rec.question_id]),
    )
    monkeypatch.setitem(
        serial.__globals__, "compute_group_flops", lambda model, records: 1.0
    )
    ctrl = SimpleNamespace(
        config=OnlineDualConfig(),
        get_frozen_state=lambda: dict(
            initial_lambdas={0.5: (True, 0.5)}, train_cost_unit=2.0
        ),
        policy=SimpleNamespace(predict_features=lambda x: (x[0], np.array([2.0]))),
    )
    large_calls = []

    def small(q):
        return SimpleNamespace(
            question_id=q["question_id"], finish_reason="stop", completion_tokens=4
        ), {}

    def large(q):
        large_calls.append(q["question_id"])
        return small(q)

    rows = list(serial([dict(question_id=i) for i in (0, 1)], small, large, ctrl, 0.5))
    assert large_calls == [1]
    assert [r["spend"] for r, _ in rows] == [0.5, 1.0]
    assert [r["tokens"] for r, _ in rows] == [4, 8]


def test_l4_paired_measurements():
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results" / "l4"
    with (root / "probe.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for row in rows:
        assert float(row["seconds"]) * float(row["tps"]) == pytest.approx(64 * 256)
    hashes = {
        r["fingerprints_sha256"] for r in rows if r["cell"] in {"graphs18", "default90"}
    }
    assert len(hashes) == 1
    with (root / "live.csv").open() as f:
        live = list(csv.DictReader(f))
    a, b = ([r for r in live if r["engine"] == name] for name in ("eager", "graphs"))
    assert len(a) == len(b) == 16
    assert [(r["id"], r["upgrade"], r["correct"]) for r in a] == [
        (r["id"], r["upgrade"], r["correct"]) for r in b
    ]
    assert (
        sum(
            (x["large_sha"] or x["small_sha"]) != (y["large_sha"] or y["small_sha"])
            for x, y in zip(a, b)
        )
        == 5
    )

    def seconds(rows):
        return sum(float(r["elapsed"]) for r in rows)

    assert 1 - seconds(b) / seconds(a) == pytest.approx(0.288, abs=0.0005)
