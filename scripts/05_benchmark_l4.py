#!/usr/bin/env python3
"""Stage 5: Iso-concurrency NVIDIA L4 serving benchmark (two-stage vs co-located VRAM).

Runtime note (GCP L4 / Ubuntu 24.04 / CUDA 13.0 runtime + vLLM 0.34.0):
  When `nvidia-cuda-nvcc` (13.5) and `nvidia-cuda-runtime` (13.0) headers mismatch during
  FlashInfer JIT compilation, export `VLLM_USE_FLASHINFER_SAMPLER=0` before running with
  `--backend vllm` (uses vLLM's native PyTorch GPU sampler with identical lossless semantics;
  also ensure `python3.12-dev` and `build-essential` are installed for Triton JIT).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from cascade.accounting.flops import DEFAULT_MODELS_CONFIG, load_models_config
from cascade.accounting.serving import (
    DEFAULT_SERVING_CONFIG,
    ServingBenchmarkArtifact,
    ServingRunResult,
    load_serving_benchmark,
    load_serving_config,
    save_serving_benchmark,
)
from cascade.data.loaders import read_problems_jsonl
from cascade.data.prompts import build_chat_prompt

COLOCATED_LEVEL2_VRAM_FALLBACK: dict[str, float] = {
    "1.5B": 0.22,
    "7B": 0.73,
}

_OOM_MARKERS = (
    "out of memory",
    "outofmemoryerror",
    "no available memory for the cache blocks",
    "kv cache",
    "free memory on device",
    "not enough memory",
    "gpu memory utilization",
    "cuda error: out of memory",
)


def _is_oom_error(message: str) -> bool:
    low = message.lower()
    return any(marker in low for marker in _OOM_MARKERS)


def _build_attempt_ladder(
    *,
    regime: str,
    model_key: str,
    base_util: float,
    force_eager: bool = False,
) -> list[tuple[str, float, bool]]:
    """Return ordered `(level_tag, gpu_memory_utilization, enforce_eager)` attempts."""
    attempts: list[tuple[str, float, bool]] = []
    if force_eager:
        attempts.append(("level1_enforce_eager", base_util, True))
    else:
        attempts.append(("default", base_util, False))
        if regime == "colocated_vram":
            attempts.append(("level1_enforce_eager", base_util, True))
    if regime == "colocated_vram" and model_key in COLOCATED_LEVEL2_VRAM_FALLBACK:
        l2_util = COLOCATED_LEVEL2_VRAM_FALLBACK[model_key]
        if l2_util > base_util + 1e-6:
            attempts.append(("level2_adjusted_vram_eager", l2_util, True))
    return attempts


def _detect_git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _detect_gpu_name(default_name: str) -> str:
    if shutil.which("nvidia-smi") is None:
        return default_name
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        line = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
        return line or default_name
    except Exception:
        return default_name


def select_stratified_cohort(
    problems: Sequence[dict[str, Any]],
    *,
    warmup_n: int,
    timed_n: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select deterministic difficulty-stratified warmup and timed question lists."""
    if not problems:
        raise ValueError("Cannot select benchmark cohort from an empty problem list")
    rng = random.Random(seed)
    by_level: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in problems:
        lv = row.get("difficulty") if row.get("difficulty") is not None else row.get("level")
        by_level[lv].append(row)

    ordered_levels = sorted(by_level.keys(), key=lambda x: (-1 if x is None else int(x)))
    queues: list[list[dict[str, Any]]] = []
    for lv in ordered_levels:
        bucket = list(by_level[lv])
        rng.shuffle(bucket)
        queues.append(bucket)

    interleaved: list[dict[str, Any]] = []
    max_len = max(len(q) for q in queues)
    for i in range(max_len):
        for q in queues:
            if i < len(q):
                interleaved.append(q[i])

    # For tiny synthetic test datasets, deterministically cycle if total < warmup_n + timed_n
    needed = warmup_n + timed_n
    if len(interleaved) < needed:
        reps = math.ceil(needed / len(interleaved))
        interleaved = (interleaved * reps)[:needed]

    warmup = interleaved[:warmup_n]
    timed = interleaved[warmup_n : warmup_n + timed_n]
    return warmup, timed


def _mock_measure_cell(
    *,
    regime: str,
    entry: dict[str, Any],
    protocol: dict[str, Any],
    hourly_usd: float,
    timed_questions: Sequence[dict[str, Any]],
) -> ServingRunResult:
    """Deterministic physically-consistent mock L4 measurement (strictly CPU-only)."""
    model_key = str(entry["model"])
    decode_mode = str(entry["decode_mode"])
    k = int(entry["k"])
    conc = int(protocol["serving_concurrency"])
    repeats = int(protocol["repeats"])
    util = float(entry["gpu_memory_utilization"])
    n_q = len(timed_questions)

    # Realistic L4 iso-concurrency (conc=16) steady-state output throughput baselines (tok/s)
    base_tps = {
        ("0.5B", "greedy"): 1320.0,
        ("1.5B", "greedy"): 640.0,
        ("7B", "greedy"): 185.0,
        ("0.5B", "sample4"): 1580.0,
        ("1.5B", "sample4"): 760.0,
    }[(model_key, decode_mode)]

    # Realistic VRAM co-location KV-cache squeeze multipliers
    coloc_mult = {
        "0.5B": 0.91,  # ~9% drop
        "1.5B": 0.88,  # ~12% drop
        "7B": 0.82,    # ~18% drop
    }[model_key]
    target_tps = base_tps if regime == "two_stage_batched" else base_tps * coloc_mult

    # Realistic cold-start & warmup durations (strictly excluded from steady-state USD)
    cold_load_s = {"0.5B": 18.4, "1.5B": 31.2, "7B": 76.5}[model_key]
    if regime == "colocated_vram":
        cold_load_s *= 1.05

    avg_prompt = 88
    avg_comp = {"0.5B": 420, "1.5B": 460, "7B": 510}[model_key]
    total_prompt = n_q * avg_prompt
    total_comp = n_q * k * avg_comp

    rng = random.Random(f"mock-l4|{protocol['seed']}|{regime}|{model_key}|{decode_mode}")
    steady_runs: list[float] = []
    tps_runs: list[float] = []
    for _ in range(repeats):
        jitter = rng.uniform(0.985, 1.015)
        tps = target_tps * jitter
        sec = total_comp / tps
        steady_runs.append(round(sec, 4))
        tps_runs.append(total_comp / round(sec, 4))

    steady_mean = float(np.mean(steady_runs))
    steady_std = float(np.std(steady_runs, ddof=1)) if len(steady_runs) > 1 else 0.0
    tps_mean = float(np.mean(tps_runs))
    tps_std = float(np.std(tps_runs, ddof=1)) if len(tps_runs) > 1 else 0.0
    warmup_s = round((int(protocol["warmup_questions"]) * k * avg_comp) / target_tps, 4)

    usd_per_sec = hourly_usd / 3600.0
    usd_per_1m = (1_000_000.0 / tps_mean) * usd_per_sec
    usd_per_q = (steady_mean / n_q) * usd_per_sec

    return ServingRunResult(
        regime=regime,
        model_key=model_key,
        decode_mode=decode_mode,
        k_samples=k,
        serving_concurrency=conc,
        gpu_memory_utilization=util,
        cold_load_s=round(cold_load_s, 3),
        warmup_s=warmup_s,
        steady_state_s_runs=tuple(steady_runs),
        steady_state_s_mean=steady_mean,
        steady_state_s_std=steady_std,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        out_tok_per_s_mean=tps_mean,
        out_tok_per_s_std=tps_std,
        usd_per_1m_out_tokens=usd_per_1m,
        usd_per_question_mean=usd_per_q,
    )


def _vllm_measure_cell(
    *,
    regime: str,
    entry: dict[str, Any],
    model_spec: dict[str, Any],
    protocol: dict[str, Any],
    hourly_usd: float,
    warmup_questions: Sequence[dict[str, Any]],
    timed_questions: Sequence[dict[str, Any]],
    enforce_eager: bool = False,
) -> tuple[ServingRunResult, str]:
    """Real GPU iso-concurrency L4 measurement (strictly lazy-imported vLLM & torch)."""
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    model_key = str(entry["model"])
    decode_mode = str(entry["decode_mode"])
    k = int(entry["k"])
    conc = int(protocol["serving_concurrency"])
    repeats = int(protocol["repeats"])
    util = float(entry["gpu_memory_utilization"])
    max_model_len = int(protocol["max_model_len"])
    max_new_tokens = int(protocol["max_new_tokens"])
    seed = int(protocol["seed"])

    t_load0 = time.perf_counter()
    llm = LLM(
        model=str(model_spec["model_id"]),
        revision=str(model_spec.get("revision")) if model_spec.get("revision") else None,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=util,
        enforce_eager=bool(enforce_eager),
        seed=seed,
        enable_prefix_caching=bool(protocol["enable_prefix_caching"]),
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cold_load_s = time.perf_counter() - t_load0
    tokenizer = llm.get_tokenizer()

    params = SamplingParams(
        n=k,
        temperature=float(entry["temperature"]),
        top_p=float(entry["top_p"]),
        max_tokens=max_new_tokens,
        seed=seed,
    )

    def _run_waves(qs: Sequence[dict[str, Any]]) -> tuple[float, int, int]:
        prompts = [build_chat_prompt(q["problem"], tokenizer) for q in qs]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        prompt_tok = 0
        comp_tok = 0
        for start in range(0, len(prompts), conc):
            wave = prompts[start : start + conc]
            outs = llm.generate(wave, params, use_tqdm=False)
            for out in outs:
                prompt_tok += len(out.prompt_token_ids)
                for comp in out.outputs:
                    comp_tok += len(comp.token_ids)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return elapsed, prompt_tok, comp_tok

    warmup_s, _, _ = _run_waves(warmup_questions)

    steady_runs: list[float] = []
    tps_runs: list[float] = []
    prompt_totals: list[int] = []
    comp_totals: list[int] = []
    for _ in range(repeats):
        sec, p_tok, c_tok = _run_waves(timed_questions)
        steady_runs.append(sec)
        tps_runs.append(c_tok / sec)
        prompt_totals.append(p_tok)
        comp_totals.append(c_tok)

    # Cleanly free GPU VRAM before launching the next cell
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    steady_mean = float(np.mean(steady_runs))
    steady_std = float(np.std(steady_runs, ddof=1)) if len(steady_runs) > 1 else 0.0
    tps_mean = float(np.mean(tps_runs))
    tps_std = float(np.std(tps_runs, ddof=1)) if len(tps_runs) > 1 else 0.0
    usd_per_sec = hourly_usd / 3600.0
    usd_per_1m = (1_000_000.0 / tps_mean) * usd_per_sec
    usd_per_q = (steady_mean / len(timed_questions)) * usd_per_sec

    res = ServingRunResult(
        regime=regime,
        model_key=model_key,
        decode_mode=decode_mode,
        k_samples=k,
        serving_concurrency=conc,
        gpu_memory_utilization=util,
        cold_load_s=cold_load_s,
        warmup_s=warmup_s,
        steady_state_s_runs=tuple(steady_runs),
        steady_state_s_mean=steady_mean,
        steady_state_s_std=steady_std,
        total_prompt_tokens=int(round(float(np.mean(prompt_totals)))),
        total_completion_tokens=int(round(float(np.mean(comp_totals)))),
        out_tok_per_s_mean=tps_mean,
        out_tok_per_s_std=tps_std,
        usd_per_1m_out_tokens=usd_per_1m,
        usd_per_question_mean=usd_per_q,
    )
    return res, getattr(vllm, "__version__", "unknown")


def _run_vllm_cell_subprocess(
    *,
    regime: str,
    entry: dict[str, Any],
    model_spec: dict[str, Any],
    protocol: dict[str, Any],
    hourly_usd: float,
    warmup_questions: Sequence[dict[str, Any]],
    timed_questions: Sequence[dict[str, Any]],
    enforce_eager: bool = False,
) -> tuple[ServingRunResult, str]:
    """Isolate each vLLM cell in a fresh Python process so CUDA VRAM is 100% reclaimed."""
    with tempfile.TemporaryDirectory(prefix="cascade_l4_cell_") as tmp_dir:
        spec_path = Path(tmp_dir) / "spec.json"
        out_path = Path(tmp_dir) / "out.json"
        spec_payload = {
            "regime": regime,
            "entry": entry,
            "model_spec": model_spec,
            "protocol": protocol,
            "hourly_usd": hourly_usd,
            "warmup_questions": list(warmup_questions),
            "timed_questions": list(timed_questions),
            "enforce_eager": bool(enforce_eager),
        }
        spec_path.write_text(json.dumps(spec_payload), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker-spec",
                str(spec_path),
                "--_worker-out",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if out_path.exists():
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            if payload.get("ok"):
                return ServingRunResult.from_dict(payload["result"]), str(payload.get("vllm_version", "unknown"))
            err = str(payload.get("error", "Unknown vLLM worker error"))
            tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
            raise RuntimeError(f"{err}\n--- worker stderr ---\n{tail}" if tail else err)
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise RuntimeError(f"vLLM cell subprocess failed (rc={proc.returncode}): {tail}")


def _execute_worker_spec(spec_path: Path, out_path: Path) -> int:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        res, vllm_ver = _vllm_measure_cell(
            regime=spec["regime"],
            entry=spec["entry"],
            model_spec=spec["model_spec"],
            protocol=spec["protocol"],
            hourly_usd=float(spec["hourly_usd"]),
            warmup_questions=spec["warmup_questions"],
            timed_questions=spec["timed_questions"],
            enforce_eager=bool(spec.get("enforce_eager", False)),
        )
        out_path.write_text(
            json.dumps({"ok": True, "result": res.to_dict(), "vllm_version": vllm_ver}),
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        out_path.write_text(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}),
            encoding="utf-8",
        )
        return 1


def _render_markdown(artifact: ServingBenchmarkArtifact) -> str:
    meta = artifact.metadata
    spot_ratio = float(meta["hourly_usd_spot"]) / float(meta["hourly_usd_ondemand"])
    lines = [
        "# Iso-Concurrency NVIDIA L4 Serving Benchmark",
        "",
        f"- **GPU / Machine**: `{meta['gpu_name']}` (`{meta['machine_type']}`)",
        f"- **Pricing**: `${meta['hourly_usd_ondemand']:.2f}/hr` on-demand (primary) · `${meta['hourly_usd_spot']:.2f}/hr` spot",
        f"- **Iso-Concurrency Discipline**: `serving_concurrency = {meta['serving_concurrency']}` across all models & regimes",
        f"- **Workload**: `{meta['timed_questions']}` timed questions × `{meta['repeats']}` repeats (+ separate warmup)",
        f"- **Co-location Measurement Mode**: `{meta.get('colocation_measurement_method', 'unknown')}`",
        "",
        "## Per-Cell Steady-State Throughput & Cost (Cold Load Reported Separately)",
        "",
        "| Regime | Model | Mode | VRAM Util | Cold Load (s) | Steady Time (s) | Out tok/s (mean ± sd) | USD/1M tok (OD) | USD/q (OD) | USD/q (Spot) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in artifact.results:
        spot_q = r.usd_per_question_mean * spot_ratio
        lines.append(
            f"| `{r.regime}` | {r.model_key} | {r.decode_mode} | {r.gpu_memory_utilization:.2f} | "
            f"{r.cold_load_s:.1f} | {r.steady_state_s_mean:.2f} ± {r.steady_state_s_std:.2f} | "
            f"{r.out_tok_per_s_mean:.1f} ± {r.out_tok_per_s_std:.1f} | "
            f"${r.usd_per_1m_out_tokens:.4f} | ${r.usd_per_question_mean:.6f} | ${spot_q:.6f} |"
        )
    lines.append("")

    if artifact.colocation_summary:
        lines.extend(
            [
                "## VRAM Co-location Tax (`colocated_vram` vs `two_stage_batched`)",
                "",
                "| Cell | Two-Stage (tok/s) | Co-located (tok/s) | Throughput Drop (%) | USD/q Increase (%) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cell_key, info in artifact.colocation_summary.items():
            lines.append(
                f"| `{cell_key}` | {info['two_stage_out_tok_per_s']:.1f} | "
                f"{info['colocated_out_tok_per_s']:.1f} | "
                f"{info['throughput_drop_pct']:+.2f}% | "
                f"{info['usd_per_question_increase_pct']:+.2f}% |"
            )
        lines.append("")

    cell_notes = meta.get("cell_notes") or {}
    if cell_notes:
        lines.extend(
            [
                "## Cell Execution Notes & Fallback Provenance",
                "",
                "| Cell | Level | VRAM Util | enforce_eager | Note |",
                "|---|---|---:|---:|---|",
            ]
        )
        for cell_key, note in sorted(cell_notes.items()):
            lines.append(
                f"| `{cell_key}` | `{note.get('level', 'default')}` | "
                f"{float(note.get('gpu_memory_utilization', 0.0)):.2f} | "
                f"{'true' if note.get('enforce_eager') else 'false'} | "
                f"{note.get('note', '')} |"
            )
        lines.append("")

    infeasible = meta.get("infeasible_cells") or []
    if infeasible:
        lines.extend(
            [
                "## Physically Infeasible Cells (Recorded Real OOM Bounds)",
                "",
                "| Regime | Model | Mode | Attempted Configs | Error Summary |",
                "|---|---|---|---|---|",
            ]
        )
        for item in infeasible:
            att_str = ", ".join(
                f"util={a['gpu_memory_utilization']:.2f}/eager={a['enforce_eager']}"
                for a in item.get("attempts", [])
            )
            err_short = str(item.get("error", "")).replace("\n", " ").replace("|", "/")[:160]
            lines.append(
                f"| `{item['regime']}` | {item['model']} | {item['decode_mode']} | "
                f"`{att_str}` | {err_short} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_benchmark(
    *,
    config_path: Path = DEFAULT_SERVING_CONFIG,
    models_config_path: Path = DEFAULT_MODELS_CONFIG,
    data_dir: Path = Path("data"),
    output_dir: Path = Path("artifacts/serving"),
    backend: str = "vllm",
    regimes: str = "all",
    dry_run: bool = False,
    force_eager: bool = False,
    merge_existing: bool = False,
    vllm_cell_runner: Optional[Callable[..., tuple[ServingRunResult, str]]] = None,
) -> ServingBenchmarkArtifact | list[dict[str, Any]]:
    cfg = load_serving_config(config_path)
    models_cfg = load_models_config(models_config_path)["models"]
    hw = cfg["hardware"]
    protocol = cfg["protocol"]

    selected_regimes = list(cfg["regimes"].keys()) if regimes == "all" else [regimes]
    for reg in selected_regimes:
        if reg not in cfg["regimes"]:
            raise ValueError(f"Unknown regime {reg!r}; available: {sorted(cfg['regimes'])}")

    planned_cells: list[dict[str, Any]] = []
    for reg in selected_regimes:
        for entry in cfg["regimes"][reg]["entries"]:
            m_key = str(entry["model"])
            if m_key not in models_cfg:
                raise ValueError(f"Serving entry references unknown model {m_key!r}")
            planned_cells.append(
                {
                    "regime": reg,
                    "model": m_key,
                    "model_id": models_cfg[m_key]["model_id"],
                    "decode_mode": entry["decode_mode"],
                    "k": int(entry["k"]),
                    "serving_concurrency": int(protocol["serving_concurrency"]),
                    "gpu_memory_utilization": float(entry["gpu_memory_utilization"]),
                    "timed_questions": int(protocol["timed_questions"]),
                    "repeats": int(protocol["repeats"]),
                }
            )

    if dry_run:
        print(f"DRY RUN — validated {len(planned_cells)} iso-concurrency L4 benchmark cell(s):")
        print(
            f"{'regime':<20} {'model':<5} {'mode':<8} {'k':>2} {'conc':>4} {'vram':>5} {'timed_q':>7} {'reps':>4}"
        )
        for c in planned_cells:
            print(
                f"{c['regime']:<20} {c['model']:<5} {c['decode_mode']:<8} {c['k']:>2} "
                f"{c['serving_concurrency']:>4} {c['gpu_memory_utilization']:>5.2f} "
                f"{c['timed_questions']:>7} {c['repeats']:>4}"
            )
        return planned_cells

    dataset_name = str(protocol["dataset"])
    data_file = data_dir / f"{dataset_name}.jsonl"
    if data_file.exists():
        problems = read_problems_jsonl(data_file)
    elif backend == "mock":
        problems = [
            {
                "question_id": f"mock-math-{i:03d}",
                "problem": f"Compute {i + 3} * {i + 5}.",
                "answer": str((i + 3) * (i + 5)),
                "difficulty": (i % 5) + 1,
            }
            for i in range(int(protocol["warmup_questions"]) + int(protocol["timed_questions"]))
        ]
    else:
        raise FileNotFoundError(f"Missing prepared benchmark dataset: {data_file}")

    warmup_qs, timed_qs = select_stratified_cohort(
        problems,
        warmup_n=int(protocol["warmup_questions"]),
        timed_n=int(protocol["timed_questions"]),
        seed=int(protocol["seed"]),
    )

    primary_tier = str(hw.get("primary_pricing_tier", "ondemand"))
    hourly_primary = float(
        hw["hourly_usd_ondemand"] if primary_tier == "ondemand" else hw["hourly_usd_spot"]
    )

    results_by_key: dict[tuple[str, str, str], ServingRunResult] = {}
    cell_notes: dict[str, dict[str, Any]] = {}
    infeasible_cells: list[dict[str, Any]] = []
    vllm_version = "mock"

    existing_json = output_dir / "l4_benchmark.json"
    if merge_existing and existing_json.exists():
        prev = load_serving_benchmark(existing_json)
        for r in prev.results:
            results_by_key[(r.regime, r.model_key, r.decode_mode)] = r
        cell_notes.update(dict(prev.metadata.get("cell_notes") or {}))
        infeasible_cells.extend(list(prev.metadata.get("infeasible_cells") or []))
        if prev.metadata.get("vllm_version") and prev.metadata["vllm_version"] != "mock":
            vllm_version = str(prev.metadata["vllm_version"])

    runner_fn = vllm_cell_runner or _run_vllm_cell_subprocess

    def _build_and_save_checkpoint() -> ServingBenchmarkArtifact:
        ordered_results = list(results_by_key.values())
        seen_regimes = {r.regime for r in ordered_results}
        coloc_method = (
            "mock_synthetic"
            if backend == "mock"
            else ("vram_budget_capped_kv" if "colocated_vram" in seen_regimes else "none")
        )
        metadata: dict[str, Any] = {
            "git_sha": _detect_git_sha(),
            "backend": backend,
            "gpu_name": f"{hw['gpu_name']} [mock]" if backend == "mock" else _detect_gpu_name(str(hw["gpu_name"])),
            "machine_type": str(hw["machine_type"]),
            "vllm_version": vllm_version,
            "hourly_usd_ondemand": float(hw["hourly_usd_ondemand"]),
            "hourly_usd_spot": float(hw["hourly_usd_spot"]),
            "primary_pricing_tier": primary_tier,
            "serving_concurrency": int(protocol["serving_concurrency"]),
            "max_model_len": int(protocol["max_model_len"]),
            "max_new_tokens": int(protocol["max_new_tokens"]),
            "warmup_questions": len(warmup_qs),
            "timed_questions": len(timed_qs),
            "repeats": int(protocol["repeats"]),
            "colocation_measurement_method": coloc_method,
            "cell_notes": cell_notes,
            "infeasible_cells": infeasible_cells,
        }
        art = ServingBenchmarkArtifact.build(metadata, ordered_results)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_serving_benchmark(output_dir / "l4_benchmark.json", art)
        (output_dir / "l4_benchmark.md").write_text(_render_markdown(art), encoding="utf-8")
        return art

    for reg in selected_regimes:
        for entry in cfg["regimes"][reg]["entries"]:
            m_key = str(entry["model"])
            d_mode = str(entry["decode_mode"])
            cell_id = f"{reg}/{m_key}/{d_mode}"
            if merge_existing and (reg, m_key, d_mode) in results_by_key:
                print(f"[L4] SKIP {cell_id} (already measured in checkpoint)", flush=True)
                continue

            if backend == "mock":
                res = _mock_measure_cell(
                    regime=reg,
                    entry=entry,
                    protocol=protocol,
                    hourly_usd=hourly_primary,
                    timed_questions=timed_qs,
                )
                results_by_key[(reg, m_key, d_mode)] = res
                cell_notes[cell_id] = {
                    "level": "default",
                    "gpu_memory_utilization": float(entry["gpu_memory_utilization"]),
                    "enforce_eager": False,
                    "note": "mock",
                }
            elif backend == "vllm":
                attempts = _build_attempt_ladder(
                    regime=reg,
                    model_key=m_key,
                    base_util=float(entry["gpu_memory_utilization"]),
                    force_eager=force_eager,
                )
                failed_attempts: list[dict[str, Any]] = []
                succeeded = False
                for level_tag, try_util, try_eager in attempts:
                    try_entry = dict(entry)
                    try_entry["gpu_memory_utilization"] = try_util
                    print(
                        f"[L4] Running {cell_id} (attempt={level_tag}, util={try_util:.2f}, eager={try_eager})...",
                        flush=True,
                    )
                    try:
                        res, vllm_version = runner_fn(
                            regime=reg,
                            entry=try_entry,
                            model_spec=models_cfg[m_key],
                            protocol=protocol,
                            hourly_usd=hourly_primary,
                            warmup_questions=warmup_qs,
                            timed_questions=timed_qs,
                            enforce_eager=try_eager,
                        )
                        results_by_key[(reg, m_key, d_mode)] = res
                        cell_notes[cell_id] = {
                            "level": level_tag,
                            "gpu_memory_utilization": try_util,
                            "enforce_eager": try_eager,
                            "note": (
                                "succeeded on first attempt"
                                if not failed_attempts
                                else f"fallback after {len(failed_attempts)} OOM attempt(s)"
                            ),
                        }
                        # Drop any stale infeasible record for this cell if it now succeeded
                        infeasible_cells[:] = [
                            item
                            for item in infeasible_cells
                            if not (
                                item["regime"] == reg
                                and item["model"] == m_key
                                and item["decode_mode"] == d_mode
                            )
                        ]
                        print(
                            f"[L4] DONE {cell_id}: {res.out_tok_per_s_mean:.1f} ± {res.out_tok_per_s_std:.1f} tok/s "
                            f"(cold={res.cold_load_s:.1f}s, USD/q=${res.usd_per_question_mean:.6f})",
                            flush=True,
                        )
                        succeeded = True
                        break
                    except Exception as exc:
                        err_msg = str(exc)
                        failed_attempts.append(
                            {
                                "level": level_tag,
                                "gpu_memory_utilization": try_util,
                                "enforce_eager": try_eager,
                                "error": err_msg[-600:],
                            }
                        )
                        if reg == "colocated_vram" and _is_oom_error(err_msg):
                            print(
                                f"[L4] OOM on {cell_id} ({level_tag}, util={try_util:.2f}, eager={try_eager}); "
                                f"advancing fallback ladder...",
                                flush=True,
                            )
                            continue
                        raise

                if not succeeded:
                    # Level 3: record genuine physical OOM bound without fabricating numbers
                    infeasible_cells[:] = [
                        item
                        for item in infeasible_cells
                        if not (
                            item["regime"] == reg
                            and item["model"] == m_key
                            and item["decode_mode"] == d_mode
                        )
                    ]
                    infeasible_cells.append(
                        {
                            "regime": reg,
                            "model": m_key,
                            "decode_mode": d_mode,
                            "attempts": failed_attempts,
                            "error": failed_attempts[-1]["error"] if failed_attempts else "OOM",
                        }
                    )
                    cell_notes[cell_id] = {
                        "level": "level3_physically_infeasible",
                        "gpu_memory_utilization": float(entry["gpu_memory_utilization"]),
                        "enforce_eager": True,
                        "note": "Physically OOM on 24GB L4 across all fallback levels",
                    }
                    print(f"[L4] LEVEL-3 RECORDED INFEASIBLE: {cell_id}", flush=True)

                # Incrementally checkpoint after each real GPU cell
                if results_by_key:
                    _build_and_save_checkpoint()
            else:
                raise ValueError(f"Unknown backend {backend!r}")

    if not results_by_key:
        raise RuntimeError("No serving benchmark cells succeeded")
    return _build_and_save_checkpoint()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SERVING_CONFIG)
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/serving"))
    parser.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    parser.add_argument("--regimes", choices=["two_stage_batched", "colocated_vram", "all"], default="all")
    parser.add_argument("--enforce-eager", action="store_true", help="Start with enforce_eager=True for vLLM cells")
    parser.add_argument("--merge-existing", action="store_true", help="Merge with existing l4_benchmark.json in output-dir")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--_worker-spec", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._worker_spec is not None and args._worker_out is not None:
        return _execute_worker_spec(args._worker_spec, args._worker_out)
    out = run_benchmark(
        config_path=args.config,
        models_config_path=args.models_config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        backend=args.backend,
        regimes=args.regimes,
        dry_run=args.dry_run,
        force_eager=args.enforce_eager,
        merge_existing=args.merge_existing,
    )
    if not args.dry_run and isinstance(out, ServingBenchmarkArtifact):
        print(
            f"L4 benchmark complete ({len(out.results)} cells, "
            f"infeasible={len(out.metadata.get('infeasible_cells', []))}, "
            f"conc={out.metadata['serving_concurrency']}) -> {args.output_dir / 'l4_benchmark.json'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
