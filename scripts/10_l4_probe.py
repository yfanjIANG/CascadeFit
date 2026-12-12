"""Isolated fixed-length L4 diagnostic. No GPU initialization without --run."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

from cascade.accounting.flops import load_models_config
from cascade.data.loaders import read_problems_jsonl
from cascade.data.prompts import build_chat_prompt

# Each cell gets a new process. Do not replace a failed graph cell with eager.
CELLS = {
    "default90": dict(gpu_memory_utilization=0.90, enforce_eager=False),
    "eager90": dict(gpu_memory_utilization=0.90, enforce_eager=True),
    "eager18": dict(gpu_memory_utilization=0.18, enforce_eager=True),
    "default18": dict(gpu_memory_utilization=0.18, enforce_eager=False),
    "native18": dict(gpu_memory_utilization=0.18, enforce_eager=False),
    "graphs18": dict(
        gpu_memory_utilization=0.18,
        enforce_eager=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
    ),
}


def cohort():
    select = importlib.import_module("05_benchmark_l4").select_stratified_cohort
    return select(
        read_problems_jsonl(Path("data/math500.jsonl")), warmup_n=8, timed_n=64, seed=42
    )


def digest(ids):
    return hashlib.sha256(
        json.dumps(list(ids), separators=(",", ":")).encode()
    ).hexdigest()


def worker(cell, destination):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__.split("+")[0] != "0.34.0":
        raise RuntimeError(f"Expected vLLM 0.34.0, got {vllm.__version__}")
    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expose one NVIDIA L4")
    spec = load_models_config()["models"]["1.5B"]
    warm, timed = cohort()
    start = time.perf_counter()
    engine = LLM(
        model=spec["model_id"],
        revision=spec["revision"],
        dtype="bfloat16",
        max_model_len=4096,
        **({} if cell == "native18" else {"max_num_seqs": 16}),
        enable_prefix_caching=False,
        seed=42,
        **CELLS[cell],
    )
    cold = time.perf_counter() - start
    tokenizer = engine.get_tokenizer()
    params = SamplingParams(temperature=0.0, seed=42, max_tokens=256, ignore_eos=True)

    def generate(qs):
        prompts = [build_chat_prompt(q["problem"], tokenizer) for q in qs]
        outputs = []
        start = time.perf_counter()
        for i in range(0, len(qs), 16):
            outputs.extend(engine.generate(prompts[i : i + 16], params, use_tqdm=False))
        seconds = time.perf_counter() - start
        fingerprints = {}
        for q, o in zip(qs, outputs, strict=True):
            tokens = o.outputs[0].token_ids
            if len(tokens) != 256:
                raise RuntimeError("unexpected output length")
            fingerprints[q["question_id"]] = [
                digest(o.prompt_token_ids),
                digest(tokens),
            ]
        return seconds, fingerprints

    generate(warm)
    seconds, ids = generate(timed)
    destination.write_text(
        json.dumps(
            dict(
                cell=cell,
                options=CELLS[cell],
                max_num_seqs=None if cell == "native18" else 16,
                revision=spec["revision"],
                gpu=torch.cuda.get_device_name(0),
                vllm=vllm.__version__,
                cold_s=cold,
                seconds=seconds,
                tps=len(timed) * 256 / seconds,
                fingerprints=ids,
            ),
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--worker", choices=CELLS, help=argparse.SUPPRESS)
    p.add_argument("--out", type=Path, default=Path("artifacts/l4_probe"))
    p.add_argument("--rounds", type=int, choices=[1, 2, 3, 4], default=2)
    p.add_argument(
        "--controls",
        action="store_true",
        help="Add 18% VRAM default capture with and without max_num_seqs=16",
    )
    args = p.parse_args()
    selected = {
        k: v
        for k, v in CELLS.items()
        if args.controls or k not in {"default18", "native18"}
    }
    if args.worker:
        if not args.run:
            p.error("worker requires --run")
        worker(args.worker, args.out)
        return
    warm, timed = cohort()
    if (
        len(warm) != 8
        or len(timed) != 64
        or len({x["question_id"] for x in warm + timed}) != 72
    ):
        raise ValueError("Invalid prompt cohort")
    print(
        json.dumps(
            {
                "rounds": args.rounds,
                "requests_per_cell": 64,
                "tokens_each": 256,
                "cells": selected,
            },
            indent=2,
        )
    )
    if not args.run:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    reference = None
    for i in range(args.rounds):
        for name in list(selected)[:: 1 if i % 2 == 0 else -1]:
            path = args.out / f"{i}-{name}.json"
            with path.with_suffix(".log").open("w") as log:
                proc = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--run",
                        "--worker",
                        name,
                        "--out",
                        str(path),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            row = dict(cell=name, round=i, exit_code=proc.returncode)
            if proc.returncode == 0:
                result = json.loads(path.read_text())
                ids = result["fingerprints"]
                if reference is None and name == "default90":
                    reference = ids
                row.update(
                    tps=result["tps"],
                    seconds=result["seconds"],
                    matches_default=reference is not None and ids == reference,
                )
            rows.append(row)
            (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
            print(row, flush=True)
    if any(not r.get("matches_default") for r in rows):
        raise SystemExit(
            "Incomplete or non-identical outputs. See cell logs and summary."
        )


if __name__ == "__main__":
    main()
