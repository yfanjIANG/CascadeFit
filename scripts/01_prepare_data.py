#!/usr/bin/env python3
"""Stage 1: Prepare deduplicated calibration splits and evaluation benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cascade.data.loaders import (
    DEFAULT_DATASETS_CONFIG,
    assert_disjoint,
    build_gsm8k_calibration,
    build_math_calibration,
    load_dataset_config,
    load_gsm8k_hf,
    load_gsm_symbolic_hf,
    load_math500_hf,
    load_math_train_hf,
    write_problems_jsonl,
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _generate_mock_splits(seed: int = 17) -> dict[str, list[dict[str, Any]]]:
    """Generate small, disjoint synthetic benchmark & calibration splits without network access."""
    subjects = ["algebra", "geometry", "number_theory", "prealgebra", "precalculus"]

    # Evaluation splits
    math500: list[dict[str, Any]] = []
    for lv in range(1, 6):
        for idx in range(5):
            a, b = lv * 3 + idx + 1, idx + 2
            math500.append(
                {
                    "question_id": f"math500-mock-l{lv}-{idx:03d}",
                    "dataset": "math500",
                    "split": "test",
                    "problem": f"[EVAL-MATH500 L{lv} #{idx}] Compute {a} * {b} + {lv}.",
                    "answer": str(a * b + lv),
                    "difficulty": lv,
                    "subject": subjects[idx % len(subjects)],
                }
            )

    gsm8k_test: list[dict[str, Any]] = []
    for idx in range(20):
        x, y = 10 + idx, 3 + (idx % 5)
        gsm8k_test.append(
            {
                "question_id": f"gsm8k-test-{idx:04d}",
                "dataset": "gsm8k_test",
                "split": "test",
                "problem": f"[EVAL-GSM8K #{idx}] Maya has {x} books and buys {y} more. How many total?",
                "answer": str(x + y),
                "difficulty": None,
                "subject": None,
            }
        )

    gsm_symbolic: list[dict[str, Any]] = []
    for tpl in range(5):
        for var in range(3):
            x, y = 20 + tpl * 2 + var, 4 + var
            gsm_symbolic.append(
                {
                    "question_id": f"gsmsym-{tpl}-{var}",
                    "dataset": "gsm_symbolic",
                    "split": "test",
                    "problem": f"[EVAL-GSMSYM T{tpl} V{var}] Noah packs {x} boxes with {y} pens each. Total pens?",
                    "answer": str(x * y),
                    "difficulty": None,
                    "subject": None,
                    "original_id": tpl,
                }
            )

    # Raw training pools (include intentional duplicates to exercise deduplication gate)
    math_train_raw: list[dict[str, Any]] = [
        # Intentional duplicate of math500[0] that build_math_calibration must strip
        {**math500[0], "question_id": "mathtrain-dup-00000", "dataset": "math_train", "split": "train"}
    ]
    for lv in range(1, 6):
        for idx in range(10):
            a, b = lv * 7 + idx + 2, idx + 3
            math_train_raw.append(
                {
                    "question_id": f"mathtrain-mock-l{lv}-{idx:05d}",
                    "dataset": "math_train",
                    "split": "train",
                    "problem": f"[CAL-MATH L{lv} #{idx}] Find the value of {a} + {b} * {lv}.",
                    "answer": str(a + b * lv),
                    "difficulty": lv,
                    "subject": subjects[idx % len(subjects)],
                }
            )

    gsm_train_raw: list[dict[str, Any]] = [
        # Intentional duplicate of gsm8k_test[0]
        {**gsm8k_test[0], "question_id": "gsm8k-train-dup", "dataset": "gsm8k_train", "split": "train"}
    ]
    for idx in range(30):
        x, y = 50 + idx, 5 + (idx % 4)
        gsm_train_raw.append(
            {
                "question_id": f"gsm8k-train-{idx:04d}",
                "dataset": "gsm8k_train",
                "split": "train",
                "problem": f"[CAL-GSM8K #{idx}] Liam earns {x} dollars and spends {y} dollars. Remaining?",
                "answer": str(x - y),
                "difficulty": None,
                "subject": None,
            }
        )

    math_train_cal = build_math_calibration(
        math_train_raw, math500, sample_size=25, levels=(1, 2, 3, 4, 5), seed=seed
    )
    gsm8k_train_cal = build_gsm8k_calibration(gsm_train_raw, gsm8k_test, sample_size=20, seed=seed)

    return {
        "math_train_cal": math_train_cal,
        "gsm8k_train_cal": gsm8k_train_cal,
        "math500": math500,
        "gsm8k_test": gsm8k_test,
        "gsm_symbolic": gsm_symbolic,
    }


def _load_real_splits(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    eval_cfg = cfg["evaluation"]
    cal_cfg = cfg["calibration"]

    math500 = load_math500_hf(
        source=eval_cfg["math500"]["source"],
        split=eval_cfg["math500"]["split"],
    )
    gsm8k_test = load_gsm8k_hf(
        split=eval_cfg["gsm8k_test"]["split"],
        source=eval_cfg["gsm8k_test"]["source"],
        config=eval_cfg["gsm8k_test"]["config"],
    )
    gsm_symbolic = load_gsm_symbolic_hf(
        source=eval_cfg["gsm_symbolic"]["source"],
        config=eval_cfg["gsm_symbolic"]["config"],
        split=eval_cfg["gsm_symbolic"]["split"],
        per_template=int(eval_cfg["gsm_symbolic"]["per_template"]),
    )

    math_train_raw = load_math_train_hf(
        source=cal_cfg["math_train_cal"]["source"],
        subjects=cal_cfg["math_train_cal"]["subjects"],
    )
    gsm_train_raw = load_gsm8k_hf(
        split=cal_cfg["gsm8k_train_cal"]["split"],
        source=cal_cfg["gsm8k_train_cal"]["source"],
        config=cal_cfg["gsm8k_train_cal"]["config"],
    )

    math_train_cal = build_math_calibration(
        math_train_raw,
        math500,
        sample_size=int(cal_cfg["math_train_cal"]["sample_size"]),
        levels=tuple(int(x) for x in cal_cfg["math_train_cal"]["levels"]),
        seed=int(cal_cfg["math_train_cal"]["seed"]),
    )
    gsm8k_train_cal = build_gsm8k_calibration(
        gsm_train_raw,
        gsm8k_test,
        sample_size=int(cal_cfg["gsm8k_train_cal"]["sample_size"]),
        seed=int(cal_cfg["gsm8k_train_cal"]["seed"]),
    )

    return {
        "math_train_cal": math_train_cal,
        "gsm8k_train_cal": gsm8k_train_cal,
        "math500": math500,
        "gsm8k_test": gsm8k_test,
        "gsm_symbolic": gsm_symbolic,
    }


def prepare_data(
    *,
    config_path: Path = DEFAULT_DATASETS_CONFIG,
    output_dir: Path = Path("data"),
    mock: bool = False,
) -> dict[str, Any]:
    """Prepare all 5 splits, enforce zero train/test overlap, and write manifest.json."""
    cfg = load_dataset_config(config_path)
    seed = int(cfg.get("random_seed", 17))
    splits = _generate_mock_splits(seed=seed) if mock else _load_real_splits(cfg)

    # Hard anti-leakage gate before writing any file to disk
    cal_rows = splits["math_train_cal"] + splits["gsm8k_train_cal"]
    eval_rows = splits["math500"] + splits["gsm8k_test"] + splits["gsm_symbolic"]
    assert_disjoint(splits["math_train_cal"], splits["math500"])
    assert_disjoint(splits["gsm8k_train_cal"], splits["gsm8k_test"])
    assert_disjoint(cal_rows, eval_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_splits: dict[str, Any] = {}
    for name, rows in splits.items():
        out_file = write_problems_jsonl(output_dir / f"{name}.jsonl", rows)
        lv_counts = Counter(str(r["difficulty"]) for r in rows if r.get("difficulty") is not None)
        manifest_splits[name] = {
            "file": out_file.name,
            "n_questions": len(rows),
            "difficulty_counts": dict(sorted(lv_counts.items())),
            "sha256": _file_sha256(out_file),
        }

    manifest = {
        "mock": mock,
        "seed": seed,
        "leakage_check": "passed",
        "splits": manifest_splits,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate synthetic disjoint splits locally without Hugging Face network access.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = prepare_data(config_path=args.config, output_dir=args.output_dir, mock=args.mock)
    for name, info in manifest["splits"].items():
        print(f"  {name:<18} n={info['n_questions']:>4}  sha256={info['sha256'][:12]}  levels={info['difficulty_counts']}")
    print(f"Manifest written to {args.output_dir / 'manifest.json'} (leakage_check={manifest['leakage_check']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
