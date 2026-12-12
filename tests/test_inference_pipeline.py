"""Unit, invariant, crash-resume, and end-to-end CLI tests for Phase 2 inference pipeline."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cascade.inference.logprobs import (
    TokenSignal,
    append_traces_gz,
    compute_token_signals,
    make_trace_record,
    read_traces_gz,
    summarize_logprobs,
)
from cascade.inference.runner import (
    MockRunner,
    load_inference_config,
    resolve_run_config,
)
from cascade.schemas import GenerationRecord, GradeRecord, LogprobStats, RunMetadata, from_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Hand-calculated analytical precision test (4 steps, top-3 logprobs)
# ---------------------------------------------------------------------------
def test_logprob_signals_and_summary_analytical_precision():
    """Verify compute_token_signals and summarize_logprobs against hand-computed values (< 1e-6)."""
    steps = [
        [math.log(0.70), math.log(0.20), math.log(0.10)],
        [math.log(0.50), math.log(0.30), math.log(0.20)],
        [math.log(0.90), math.log(0.05), math.log(0.05)],
        [math.log(0.40), math.log(0.40), math.log(0.20)],
    ]
    signals = compute_token_signals(steps)
    assert len(signals) == 4

    # Hand-calculated per-step values (since each row sums to 1.0, p_tilde == exp(lp))
    expected_chosen = [math.log(0.70), math.log(0.50), math.log(0.90), math.log(0.40)]
    expected_probs = [
        (0.70, 0.20, 0.10),
        (0.50, 0.30, 0.20),
        (0.90, 0.05, 0.05),
        (0.40, 0.40, 0.20),
    ]
    expected_ent = [-sum(p * math.log(p) for p in row) for row in expected_probs]
    expected_mgn = [
        math.log(0.70) - math.log(0.20),
        math.log(0.50) - math.log(0.30),
        math.log(0.90) - math.log(0.05),
        math.log(0.40) - math.log(0.40),
    ]

    for idx, sig in enumerate(signals):
        assert sig.chosen_lp == pytest.approx(expected_chosen[idx], abs=1e-12)
        assert sig.entropy == pytest.approx(expected_ent[idx], abs=1e-12)
        assert sig.margin == pytest.approx(expected_mgn[idx], abs=1e-12)

    # Test with window_size=2: windows are [0:2], [1:3], [2:4] -> 3 windows, ceil(0.10*3) = 1
    stats = summarize_logprobs(signals, window_size=2)
    w_means = [
        0.5 * (expected_chosen[0] + expected_chosen[1]),
        0.5 * (expected_chosen[1] + expected_chosen[2]),
        0.5 * (expected_chosen[2] + expected_chosen[3]),
    ]
    assert stats.n_tokens == 4
    assert stats.mean_logprob == pytest.approx(sum(expected_chosen) / 4, abs=1e-6)
    assert stats.sum_logprob == pytest.approx(sum(expected_chosen), abs=1e-6)
    assert stats.min_logprob == pytest.approx(min(expected_chosen), abs=1e-6)
    assert stats.min_window_conf == pytest.approx(min(w_means), abs=1e-6)
    assert stats.bottom10_window_conf == pytest.approx(min(w_means), abs=1e-6)
    assert stats.tail32_mean_logprob == pytest.approx(sum(expected_chosen) / 4, abs=1e-6)
    assert stats.mean_entropy == pytest.approx(sum(expected_ent) / 4, abs=1e-6)
    assert stats.max_entropy == pytest.approx(max(expected_ent), abs=1e-6)
    assert stats.mean_margin == pytest.approx(sum(expected_mgn) / 4, abs=1e-6)

    # Verify bottom10_window_conf averages lowest k_win = ceil(0.10 * len(W)) windows when len(W) > 10
    long_signals = [TokenSignal(chosen_lp=-0.1 * (i + 1), entropy=0.2, margin=0.5) for i in range(20)]
    long_stats = summarize_logprobs(long_signals, window_size=2)
    # 19 windows; ceil(0.10 * 19) = 2 lowest windows: indices 17 (mean -1.85) and 18 (mean -1.95)
    assert long_stats.min_window_conf == pytest.approx(-1.95, abs=1e-6)
    assert long_stats.bottom10_window_conf == pytest.approx(0.5 * (-1.95 + -1.85), abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Boundary conditions
# ---------------------------------------------------------------------------
def test_logprob_boundary_conditions():
    # n_tokens == 0
    empty = summarize_logprobs([], window_size=32)
    assert isinstance(empty, LogprobStats)
    assert empty.n_tokens == 0
    assert empty.mean_logprob == 0.0
    assert empty.mean_entropy == 0.0
    assert empty.mean_margin == 0.0

    # n_tokens == 1 with only top-1 candidate (no top-2 -> margin=0, entropy=0)
    one_sig = compute_token_signals([[-0.25]])
    assert len(one_sig) == 1
    assert one_sig[0].chosen_lp == pytest.approx(-0.25)
    assert one_sig[0].entropy == 0.0
    assert one_sig[0].margin == 0.0
    one_stats = summarize_logprobs(one_sig, window_size=32)
    assert one_stats.n_tokens == 1
    assert one_stats.min_window_conf == pytest.approx(-0.25)
    assert one_stats.bottom10_window_conf == pytest.approx(-0.25)
    assert one_stats.tail32_mean_logprob == pytest.approx(-0.25)

    # n_tokens == 5 < window_size == 32
    five_sigs = compute_token_signals([[-0.1 * (i + 1), -1.0] for i in range(5)])
    five_stats = summarize_logprobs(five_sigs, window_size=32)
    assert five_stats.n_tokens == 5
    assert five_stats.min_window_conf == pytest.approx(five_stats.mean_logprob, abs=1e-12)
    assert five_stats.bottom10_window_conf == pytest.approx(five_stats.mean_logprob, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Compressed traces round-trip, 3-decimal rounding, and deduplication
# ---------------------------------------------------------------------------
def test_compressed_traces_roundtrip_rounding_and_dedup(tmp_path):
    trace_path = tmp_path / "run.traces.jsonl.gz"
    sigs_a = [TokenSignal(chosen_lp=-0.123456, entropy=0.987654, margin=1.55555)]
    sigs_b = [TokenSignal(chosen_lp=-0.0001, entropy=0.0004, margin=0.0)]
    sigs_a_updated = [TokenSignal(chosen_lp=-0.5004, entropy=0.2501, margin=0.7509)]

    append_traces_gz(
        trace_path,
        [
            make_trace_record("q1", 0, sigs_a),
            make_trace_record("q2", 0, sigs_b),
        ],
    )
    # Second append updates (q1, 0) to verify deduplication across resume appends
    append_traces_gz(trace_path, [make_trace_record("q1", 0, sigs_a_updated)])

    loaded = read_traces_gz(trace_path)
    assert len(loaded) == 2
    by_key = {(r["question_id"], r["sample_idx"]): r["tokens"] for r in loaded}
    assert by_key[("q1", 0)] == [[-0.5, 0.25, 0.751]]
    assert by_key[("q2", 0)] == [[0.0, 0.0, 0.0]]


# ---------------------------------------------------------------------------
# 4. Lazy-import isolation (no vllm imported in CPU environment)
# ---------------------------------------------------------------------------
def test_vllm_is_strictly_lazy_loaded():
    import cascade.inference.logprobs  # noqa: F401
    import cascade.inference.runner  # noqa: F401

    assert "vllm" not in sys.modules


# ---------------------------------------------------------------------------
# 5. Crash-resume idempotency (MockRunner fail_after=4 -> resume)
# ---------------------------------------------------------------------------
def test_crash_resume_idempotency(tmp_path):
    rcfg = resolve_run_config("greedy_1.5b_math500")
    questions = [
        {
            "question_id": f"math500-q{i:03d}",
            "dataset": "math500",
            "split": "test",
            "problem": f"Compute {i + 2} * {i + 3}.",
            "answer": str((i + 2) * (i + 3)),
            "difficulty": (i % 5) + 1,
        }
        for i in range(10)
    ]

    # Reference uninterrupted run
    full_dir = tmp_path / "full"
    MockRunner(rcfg, full_dir, resume=False).run(questions)

    # Crashed run: fail after 4 questions, also append a corrupt partial tail line
    crash_dir = tmp_path / "crashed"
    with pytest.raises(RuntimeError, match="Simulated crash after 4 questions"):
        MockRunner(rcfg, crash_dir, resume=False, fail_after=4).run(questions)

    # Simulate partial write corruption at tail of generations.jsonl
    with (crash_dir / "generations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"question_id": "corrupt-partial-line"')

    # Resume and finish remaining 6 questions
    resumed_summary = MockRunner(rcfg, crash_dir, resume=True).run(questions)
    assert resumed_summary["newly_generated"] == 6
    assert resumed_summary["total_completed"] == 10

    full_gens = from_jsonl(full_dir / "generations.jsonl", GenerationRecord)
    resumed_gens = from_jsonl(crash_dir / "generations.jsonl", GenerationRecord)
    assert len(resumed_gens) == 10
    assert len({(g.question_id, g.sample_idx) for g in resumed_gens}) == 10
    assert resumed_gens == full_gens

    full_traces = read_traces_gz(full_dir / "traces.jsonl.gz")
    resumed_traces = read_traces_gz(crash_dir / "traces.jsonl.gz")
    assert len(resumed_traces) == 10
    assert resumed_traces == full_traces


# ---------------------------------------------------------------------------
# 6. End-to-end CLI smoke test: 01 -> 02 -> 03
# ---------------------------------------------------------------------------
def test_end_to_end_cli_pipeline_mock(tmp_path):
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"

    # Step 1: prepare mock datasets
    res1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/01_prepare_data.py"), "--mock", "--output-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "leakage_check=passed" in res1.stdout
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["leakage_check"] == "passed"
    assert set(manifest["splits"]) == {
        "math_train_cal",
        "gsm8k_train_cal",
        "math500",
        "gsm8k_test",
        "gsm_symbolic",
    }

    # Step 2a: greedy_1.5b_math500 (--limit 12)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/02_run_inference.py"),
            "--run-name",
            "greedy_1.5b_math500",
            "--backend",
            "mock",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(runs_dir),
            "--limit",
            "12",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # Step 2b: sample4_0.5b_math500 (--limit 8)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/02_run_inference.py"),
            "--run-name",
            "sample4_0.5b_math500",
            "--backend",
            "mock",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(runs_dir),
            "--limit",
            "8",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # Step 3: offline grading for both runs
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/03_grade_outputs.py"),
            "--run-name",
            "greedy_1.5b_math500",
            "sample4_0.5b_math500",
            "--runs-dir",
            str(runs_dir),
            "--data-dir",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # Verify greedy outputs
    g_dir = runs_dir / "greedy_1.5b_math500"
    g_meta = RunMetadata.from_dict(json.loads((g_dir / "metadata.json").read_text(encoding="utf-8")))
    assert g_meta.run_id == "greedy_1.5b_math500"
    g_gens = from_jsonl(g_dir / "generations.jsonl", GenerationRecord)
    g_grades = from_jsonl(g_dir / "graded.jsonl", GradeRecord)
    g_traces = read_traces_gz(g_dir / "traces.jsonl.gz")
    g_summary = json.loads((g_dir / "grade_summary.json").read_text(encoding="utf-8"))
    assert len(g_gens) == len(g_grades) == len(g_traces) == 12
    assert g_summary["n_questions"] == 12
    assert g_summary["k_samples"] == 1
    assert g_summary["avg_flops_prefix_cached"] == pytest.approx(g_summary["avg_flops_naive"])
    assert g_summary["avg_kinetics_eflops"] > 0

    # Verify sample4 outputs & voting invariant
    s_dir = runs_dir / "sample4_0.5b_math500"
    s_gens = from_jsonl(s_dir / "generations.jsonl", GenerationRecord)
    s_grades = from_jsonl(s_dir / "graded.jsonl", GradeRecord)
    s_traces = read_traces_gz(s_dir / "traces.jsonl.gz")
    s_summary = json.loads((s_dir / "grade_summary.json").read_text(encoding="utf-8"))
    assert len(s_gens) == len(s_grades) == len(s_traces) == 32
    assert s_summary["n_questions"] == 8
    assert s_summary["k_samples"] == 4
    assert s_summary["avg_flops_prefix_cached"] < s_summary["avg_flops_naive"]
    assert s_summary["majority_vote_acc"] <= s_summary["oracle_pass_acc"] + 1e-12


# ---------------------------------------------------------------------------
# 7. --dry-run config completeness (all 21 runs: 15 greedy + 6 sample4)
# ---------------------------------------------------------------------------
def test_dry_run_validates_all_21_configured_runs():
    inf_cfg = load_inference_config()
    runs = inf_cfg["runs"]
    greedy_runs = [k for k, v in runs.items() if v["group"] == "greedy"]
    sample4_runs = [k for k, v in runs.items() if v["group"] == "sample4"]
    assert len(greedy_runs) == 15
    assert len(sample4_runs) == 6
    assert len(runs) == 21

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/02_run_inference.py"), "--all", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "validated 21 run(s)" in proc.stdout
    for name in runs:
        assert name in proc.stdout
