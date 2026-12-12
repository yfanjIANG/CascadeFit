"""Phase 4 tests: iso-concurrency invariants, serving cost model, lazy-load, and 6-step E2E reporting."""

from __future__ import annotations

import csv
import importlib.util
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cascade.accounting.serving import (
    ServingBenchmarkArtifact,
    ServingCostModel,
    ServingRunResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_cell(
    *,
    regime: str,
    model_key: str,
    decode_mode: str = "greedy",
    conc: int = 16,
    cold_load_s: float = 30.0,
    tps: float = 500.0,
    hourly_usd: float = 0.85,
) -> ServingRunResult:
    total_comp = 64 * 400
    steady_s = total_comp / tps
    usd_per_sec = hourly_usd / 3600.0
    return ServingRunResult(
        regime=regime,
        model_key=model_key,
        decode_mode=decode_mode,
        k_samples=1 if decode_mode == "greedy" else 4,
        serving_concurrency=conc,
        gpu_memory_utilization=0.90 if regime == "two_stage_batched" else 0.72,
        cold_load_s=cold_load_s,
        warmup_s=4.0,
        steady_state_s_runs=(steady_s, steady_s, steady_s),
        steady_state_s_mean=steady_s,
        steady_state_s_std=0.0,
        total_prompt_tokens=64 * 80,
        total_completion_tokens=total_comp,
        out_tok_per_s_mean=tps,
        out_tok_per_s_std=0.0,
        usd_per_1m_out_tokens=(1_000_000.0 / tps) * usd_per_sec,
        usd_per_question_mean=(steady_s / 64.0) * usd_per_sec,
    )


def _base_metadata(conc: int = 16) -> dict:
    return {
        "git_sha": "abc1234",
        "gpu_name": "NVIDIA L4 (24GB)",
        "machine_type": "g2-standard-8",
        "vllm_version": "mock",
        "hourly_usd_ondemand": 0.85,
        "hourly_usd_spot": 0.30,
        "primary_pricing_tier": "ondemand",
        "serving_concurrency": conc,
        "timed_questions": 64,
        "repeats": 3,
        "colocation_measurement_method": "mock_synthetic",
    }


# ---------------------------------------------------------------------------
# 1. Iso-concurrency invariant check
# ---------------------------------------------------------------------------
def test_iso_concurrency_mismatch_rejected():
    """Artifact must reject mixed serving_concurrency (e.g. 0.5B @ C=16 vs 7B @ C=1)."""
    c1 = _make_cell(regime="two_stage_batched", model_key="0.5B", conc=16, tps=1200.0)
    c2 = _make_cell(regime="two_stage_batched", model_key="7B", conc=1, tps=18.0)
    with pytest.raises(ValueError, match="Iso-concurrency invariant violated"):
        ServingBenchmarkArtifact.build(_base_metadata(conc=16), [c1, c2])


# ---------------------------------------------------------------------------
# 2. Cold-start isolation & steady-state USD monotonicity
# ---------------------------------------------------------------------------
def test_cold_start_isolation_and_cost_monotonicity():
    ts_fast = _make_cell(regime="two_stage_batched", model_key="7B", cold_load_s=50.0, tps=200.0)
    ts_slow_cold = _make_cell(regime="two_stage_batched", model_key="7B", cold_load_s=500.0, tps=200.0)
    co_squeezed = _make_cell(regime="colocated_vram", model_key="7B", cold_load_s=60.0, tps=160.0)

    art1 = ServingBenchmarkArtifact.build(_base_metadata(), [ts_fast, co_squeezed])
    art2 = ServingBenchmarkArtifact.build(_base_metadata(), [ts_slow_cold, co_squeezed])

    m1 = ServingCostModel(art1)
    m2 = ServingCostModel(art2)

    # 10x cold_load_s change leaves steady-state question USD bitwise identical
    usd_1 = m1.question_usd("7B", 512, regime="two_stage_batched")
    usd_2 = m2.question_usd("7B", 512, regime="two_stage_batched")
    assert usd_1 == usd_2
    assert m2.cold_load_seconds("7B", regime="two_stage_batched") == 500.0

    # Strict monotonicity in completion_tokens (and zero tokens -> 0.0)
    assert m1.question_usd("7B", 0, regime="two_stage_batched") == 0.0
    assert m1.question_usd("7B", 200, regime="two_stage_batched") < m1.question_usd("7B", 600, regime="two_stage_batched")

    # Co-located VRAM squeeze strictly raises per-question USD vs two-stage
    usd_co = m1.question_usd("7B", 512, regime="colocated_vram")
    assert usd_co > usd_1
    assert art1.colocation_summary["7B_greedy"]["throughput_drop_pct"] == pytest.approx(20.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Lazy-load isolation (vllm never imported on CPU)
# ---------------------------------------------------------------------------
def test_phase4_modules_do_not_import_vllm():
    import cascade.accounting.serving  # noqa: F401
    import cascade.reporting.figures  # noqa: F401

    for script_name in ("05_benchmark_l4.py", "06_build_report.py"):
        spec = importlib.util.spec_from_file_location(
            f"test_mod_{script_name[:-3]}", REPO_ROOT / "scripts" / script_name
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    assert "vllm" not in sys.modules


# ---------------------------------------------------------------------------
# 4 & 5. Full 6-step E2E Mock pipeline (4-axis) + Graceful 2-axis degradation
# ---------------------------------------------------------------------------
def test_full_6step_mock_pipeline_and_graceful_2axis_degradation(tmp_path):
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    serving_dir = tmp_path / "serving"
    eval_4ax_dir = tmp_path / "eval_4ax"
    eval_2ax_dir = tmp_path / "eval_2ax"
    res_4ax_dir = tmp_path / "results_4ax"
    res_2ax_dir = tmp_path / "results_2ax"

    # 01: Prepare mock datasets
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/01_prepare_data.py"), "--mock", "--output-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=True,
    )

    # 02: Mock inference for all 21 configured runs (--limit 30)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/02_run_inference.py"),
            "--all",
            "--backend",
            "mock",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(runs_dir),
            "--limit",
            "30",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # 03: Offline grading for all 21 runs
    run_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/03_grade_outputs.py"),
            "--run-dir",
            *[str(p) for p in run_dirs],
            "--data-dir",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # 05: Mock iso-concurrency L4 serving benchmark
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/05_benchmark_l4.py"),
            "--backend",
            "mock",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(serving_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    l4_json = serving_dir / "l4_benchmark.json"
    assert l4_json.exists() and (serving_dir / "l4_benchmark.md").exists()

    # 04 (4-axis): Offline routing ablation WITH --serving-benchmark
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/04_eval_routing.py"),
            "--runs-dir",
            str(runs_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(eval_4ax_dir),
            "--serving-benchmark",
            str(l4_json),
            "--bootstrap",
            "200",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # Verify ablation_summary.csv contains all 4 cost axes with zero NaNs
    with (eval_4ax_dir / "ablation_summary.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    observed_axes = {r["axis"] for r in rows}
    assert observed_axes == {
        "flops_prefix_cached",
        "kinetics_eflops",
        "measured_usd_two_stage",
        "measured_usd_colocated",
    }
    for r in rows:
        for col in ("realized_cost_x", "realized_acc", "delta_pp", "ci95_low_pp", "ci95_high_pp"):
            assert math.isfinite(float(r[col]))

    # 06 (4-axis): Build all 4 figures + tables.md
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/06_build_report.py"),
            "--eval-dir",
            str(eval_4ax_dir),
            "--serving-benchmark",
            str(l4_json),
            "--output-dir",
            str(res_4ax_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    expected_stems = (
        "fig1_pareto_frontiers",
        "fig2_ablation_waterfall",
        "fig3_difficulty_mechanism",
        "fig4_hardware_translation",
    )
    for stem in expected_stems:
        for ext in ("png", "pdf"):
            fpath = res_4ax_dir / "figures" / f"{stem}.{ext}"
            assert fpath.exists(), f"Missing figure: {fpath}"
            assert fpath.stat().st_size > 1024, f"Figure too small ({fpath.stat().st_size}B): {fpath}"

    tables_text = (res_4ax_dir / "tables.md").read_text(encoding="utf-8")
    assert len(tables_text) > 200
    assert not re.search(r"\bnan\b", tables_text, flags=re.IGNORECASE)
    assert "measured_usd_two_stage" in tables_text
    assert "measured_usd_colocated" in tables_text

    # 04 + 06 (2-axis graceful degradation, NO --serving-benchmark)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/04_eval_routing.py"),
            "--runs-dir",
            str(runs_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(eval_2ax_dir),
            "--bootstrap",
            "100",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/06_build_report.py"),
            "--eval-dir",
            str(eval_2ax_dir),
            "--output-dir",
            str(res_2ax_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    for stem in expected_stems:
        for ext in ("png", "pdf"):
            fpath = res_2ax_dir / "figures" / f"{stem}.{ext}"
            assert fpath.exists() and fpath.stat().st_size > 1024
    tables_2ax = (res_2ax_dir / "tables.md").read_text(encoding="utf-8")
    assert len(tables_2ax) > 200
    assert not re.search(r"\bnan\b", tables_2ax, flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# 6. 3-level colocated OOM fallback ladder & incremental regime merge
# ---------------------------------------------------------------------------
def test_colocated_oom_3level_fallback_ladder_and_merge(tmp_path):
    spec = importlib.util.spec_from_file_location("bench_l4_mod", REPO_ROOT / "scripts/05_benchmark_l4.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "serving"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/01_prepare_data.py"), "--mock", "--output-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=True,
    )

    def _fake_vllm_runner(
        *,
        regime,
        entry,
        model_spec,
        protocol,
        hourly_usd,
        warmup_questions,
        timed_questions,
        enforce_eager=False,
    ):
        m = entry["model"]
        util = float(entry["gpu_memory_utilization"])
        if regime == "colocated_vram":
            # 0.5B fails every level -> Level 3 physically infeasible
            if m == "0.5B":
                raise RuntimeError("ValueError: No available memory for the cache blocks")
            # 1.5B needs Level 2 (util >= 0.22 and eager)
            if m == "1.5B" and (not enforce_eager or util < 0.21):
                raise RuntimeError("torch.OutOfMemoryError: CUDA out of memory")
            # 7B succeeds at Level 1 (enforce_eager=True at util=0.72)
            if m == "7B" and not enforce_eager:
                raise RuntimeError("torch.OutOfMemoryError: CUDA out of memory during CUDA graph capture")
        res = mod._mock_measure_cell(
            regime=regime,
            entry=entry,
            protocol=protocol,
            hourly_usd=hourly_usd,
            timed_questions=timed_questions,
        )
        return res, "0.9.0-test"

    # Step A: run two_stage_batched first
    art1 = mod.run_benchmark(
        data_dir=data_dir,
        output_dir=out_dir,
        backend="vllm",
        regimes="two_stage_batched",
        vllm_cell_runner=_fake_vllm_runner,
    )
    assert len(art1.results) == 5

    # Step B: run colocated_vram with merge_existing=True
    art2 = mod.run_benchmark(
        data_dir=data_dir,
        output_dir=out_dir,
        backend="vllm",
        regimes="colocated_vram",
        merge_existing=True,
        vllm_cell_runner=_fake_vllm_runner,
    )
    # 5 two-stage + 3 colocated (1.5B greedy, 7B greedy, 1.5B sample4); 2 infeasible (0.5B greedy/sample4)
    assert len(art2.results) == 8
    infeasible = art2.metadata["infeasible_cells"]
    assert len(infeasible) == 2
    assert {item["model"] for item in infeasible} == {"0.5B"}

    notes = art2.metadata["cell_notes"]
    assert notes["colocated_vram/7B/greedy"]["level"] == "level1_enforce_eager"
    assert notes["colocated_vram/7B/greedy"]["enforce_eager"] is True
    assert notes["colocated_vram/1.5B/greedy"]["level"] == "level2_adjusted_vram_eager"
    assert notes["colocated_vram/1.5B/greedy"]["gpu_memory_utilization"] == pytest.approx(0.22)
    md_text = (out_dir / "l4_benchmark.md").read_text(encoding="utf-8")
    assert "Physically Infeasible Cells" in md_text
    assert "level2_adjusted_vram_eager" in md_text


# ---------------------------------------------------------------------------
# 7. Fairness Invariant: measured_usd_colocated uses exclusive two-stage B0 & 1.0x unit
# ---------------------------------------------------------------------------
def test_colocated_axis_uses_exclusive_two_stage_b0_and_unit():
    """Co-located cascades must be judged against exclusive single-model B0 and exclusive 7B USD."""
    import numpy as np
    from cascade.routing.baselines import CascadeDecisionResult
    from cascade.routing.evaluator import build_static_frontier_for_bundle, evaluate_decision
    from cascade.routing.policy import ModelSplitData, SplitBundle
    from cascade.schemas import GenerationRecord, GradeRecord, LogprobStats

    n = 40
    qids = [f"q{i:03d}" for i in range(n)]
    lps = LogprobStats(
        n_tokens=300, mean_logprob=-0.1, sum_logprob=-30.0, min_logprob=-1.0,
        p05_logprob=-0.5, p10_logprob=-0.3, bottom10_window_conf=-0.2,
        min_window_conf=-0.3, tail32_mean_logprob=-0.1, mean_entropy=0.2,
        max_entropy=0.8, p90_entropy=0.4, mean_margin=2.0, p10_margin=0.8,
    )

    def _mk_model(m: str, acc_rate: float, ts_usd: float, co_usd: float) -> ModelSplitData:
        n_ok = int(round(n * acc_rate))
        ok = np.array([1.0 if i < n_ok else 0.0 for i in range(n)], dtype=np.float64)
        gens = [
            GenerationRecord(
                question_id=q, dataset="math500", split="test", difficulty=3, sample_idx=0,
                prompt_tokens=90, completion_tokens=300, finish_reason="stop",
                raw_text="\\boxed{1}", logprob_stats=lps, ttft_ms=5.0, e2e_latency_ms=50.0, wave_id=0,
            )
            for q in qids
        ]
        grades = [
            GradeRecord(
                question_id=q, sample_idx=0, pred="1", gold="1", extraction_method="boxed",
                grade_method="string" if ok[i] >= 0.5 else "different",
                is_truncated=False, extracted_correct=bool(ok[i] >= 0.5), strict_correct=bool(ok[i] >= 0.5),
            )
            for i, q in enumerate(qids)
        ]
        return ModelSplitData(
            model_key=m,
            generations=gens,
            grades=grades,
            strict_correct=ok,
            costs={
                "measured_usd_two_stage": np.full(n, ts_usd, dtype=np.float64),
                "measured_usd_colocated": np.full(n, co_usd, dtype=np.float64),
            },
        )

    # Mirror real L4 measured rates: exclusive 0.5B=$0.000107, 1.5B=$0.000309, 7B=$0.000919;
    # colocated 0.5B=$0.000504, 1.5B=$0.000621 (0.676x excl 7B), 7B=$0.001247 (1.357x excl 7B).
    bundle = SplitBundle(
        dataset="math500",
        split="test",
        question_ids=qids,
        difficulties=[3] * n,
        models={
            "0.5B": _mk_model("0.5B", 0.35, 0.000107, 0.000504),
            "1.5B": _mk_model("1.5B", 0.55, 0.000309, 0.000621),
            "7B": _mk_model("7B", 0.80, 0.000919, 0.001247),
        },
    )

    assert bundle.reference_cost_axis("measured_usd_colocated") == "measured_usd_two_stage"
    assert bundle.cost_unit("measured_usd_colocated") == pytest.approx(0.000919, abs=1e-12)
    assert bundle.cost_unit("measured_usd_colocated") < 0.001247

    f_ts = build_static_frontier_for_bundle(bundle, "measured_usd_two_stage")
    f_co = build_static_frontier_for_bundle(bundle, "measured_usd_colocated")
    assert [(v.name, round(v.mean_cost, 6), round(v.mean_acc, 6)) for v in f_co.vertices] == [
        (v.name, round(v.mean_cost, 6), round(v.mean_acc, 6)) for v in f_ts.vertices
    ]

    # A co-located 1.5B-only policy (0% escalation) pays $0.000621 = 0.6757x of exclusive 7B
    # while only achieving 55% accuracy — far below exclusive B0(0.6757x) ≈ 67.8%.
    dec = CascadeDecisionResult(
        method="A4_online_dual",
        target_budget_x=0.50,
        feasible=False,
        escalation_prob=np.zeros(n, dtype=np.float64),
        per_q_acc=bundle.models["1.5B"].strict_correct.copy(),
        per_q_cost=bundle.models["1.5B"].costs["measured_usd_colocated"].copy(),
        stage_details={"first_stage_model": "1.5B"},
    )
    ev = evaluate_decision(dec, bundle, axis="measured_usd_colocated", static_frontier=f_co, n_boot=200, seed=42)
    assert ev["realized_cost_x"] == pytest.approx(0.000621 / 0.000919, abs=1e-6)
    assert ev["static_frontier_acc_at_realized_cost"] == pytest.approx(f_ts.accuracy_at(ev["realized_cost_x"]), abs=1e-9)
    assert ev["delta_pp"] < -10.0, f"Expected steep negative delta from co-location tax, got {ev['delta_pp']}"
