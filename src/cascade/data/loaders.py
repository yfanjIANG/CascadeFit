"""Dataset preparation, stratified calibration splits, and anti-leakage checks."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from ..eval.extraction import gsm8k_gold, last_boxed

DEFAULT_DATASETS_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "datasets.yaml"


def load_dataset_config(path: str | Path = DEFAULT_DATASETS_CONFIG) -> dict[str, Any]:
    """Load declarative dataset and split specifications from YAML."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "calibration" not in data or "evaluation" not in data:
        raise ValueError(f"Invalid dataset config at {cfg_path}")
    return data


def normalize_problem_text(text: str) -> str:
    """Whitespace- and case-insensitive canonical form for duplicate detection."""
    return " ".join(str(text).split()).lower()


def deduplicate_against(
    candidates: Iterable[dict[str, Any]],
    forbidden: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove any candidate whose normalized problem text or question_id appears in `forbidden`."""
    banned_texts = {normalize_problem_text(row["problem"]) for row in forbidden}
    banned_ids = {
        row.get("question_id") or row.get("problem_id")
        for row in forbidden
        if row.get("question_id") or row.get("problem_id")
    }
    seen_texts: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for row in candidates:
        qid = row.get("question_id") or row.get("problem_id")
        norm = normalize_problem_text(row["problem"])
        if norm in banned_texts or (qid is not None and qid in banned_ids):
            continue
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        cleaned.append(row)
    return cleaned


def assert_disjoint(
    calibration_rows: Iterable[dict[str, Any]],
    evaluation_rows: Iterable[dict[str, Any]],
) -> None:
    """Raise ValueError if calibration and evaluation splits share any question or text."""
    eval_list = list(evaluation_rows)
    cal_list = list(calibration_rows)
    eval_texts = {normalize_problem_text(row["problem"]) for row in eval_list}
    eval_ids = {
        row.get("question_id") or row.get("problem_id")
        for row in eval_list
        if row.get("question_id") or row.get("problem_id")
    }
    text_leaks = [
        row.get("question_id") or row.get("problem_id") or row["problem"][:40]
        for row in cal_list
        if normalize_problem_text(row["problem"]) in eval_texts
    ]
    id_leaks = [
        row.get("question_id") or row.get("problem_id")
        for row in cal_list
        if (row.get("question_id") or row.get("problem_id")) in eval_ids
    ]
    if text_leaks or id_leaks:
        raise ValueError(
            f"Data leakage detected between calibration and evaluation splits: "
            f"{len(text_leaks)} text overlaps, {len(id_leaks)} id overlaps"
        )


def _parse_level(value: Any) -> Optional[int]:
    try:
        return int(str(value).replace("Level", "").strip())
    except ValueError:
        return None


def build_math_calibration(
    math_train_rows: Iterable[dict[str, Any]],
    forbidden_rows: Iterable[dict[str, Any]],
    *,
    sample_size: int = 500,
    levels: tuple[int, ...] = (1, 2, 3, 4, 5),
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Build a strictly deduplicated, difficulty-stratified MATH calibration split."""
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")
    if not levels:
        raise ValueError("levels must be non-empty")

    forbidden_list = list(forbidden_rows)
    clean_pool = deduplicate_against(math_train_rows, forbidden_list)

    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in clean_pool:
        lv = row.get("difficulty") if row.get("difficulty") is not None else row.get("level")
        if lv in levels:
            by_level[int(lv)].append(row)

    rng = random.Random(seed)
    base, rem = divmod(sample_size, len(levels))
    selected: list[dict[str, Any]] = []
    for idx, lv in enumerate(levels):
        need = base + (1 if idx < rem else 0)
        pool = by_level[lv]
        if len(pool) < need:
            raise ValueError(
                f"Insufficient deduplicated MATH train problems for level {lv}: "
                f"need {need}, available {len(pool)}"
            )
        picks = rng.sample(pool, need)
        for row in picks:
            selected.append({**row, "dataset": "math_train_cal", "split": "calibration", "difficulty": lv})

    assert_disjoint(selected, forbidden_list)
    return selected


def build_gsm8k_calibration(
    gsm_train_rows: Iterable[dict[str, Any]],
    forbidden_rows: Iterable[dict[str, Any]],
    *,
    sample_size: int = 600,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Build a strictly deduplicated GSM8K calibration split."""
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")
    forbidden_list = list(forbidden_rows)
    clean_pool = deduplicate_against(gsm_train_rows, forbidden_list)
    if len(clean_pool) < sample_size:
        raise ValueError(
            f"Insufficient deduplicated GSM8K train problems: need {sample_size}, available {len(clean_pool)}"
        )
    rng = random.Random(seed)
    picks = rng.sample(clean_pool, sample_size)
    selected = [{**row, "dataset": "gsm8k_train_cal", "split": "calibration", "difficulty": None} for row in picks]
    assert_disjoint(selected, forbidden_list)
    return selected


def load_gsm8k_hf(split: str, source: str = "openai/gsm8k", config: str = "main") -> list[dict[str, Any]]:
    """Load GSM8K split from Hugging Face datasets."""
    from datasets import load_dataset

    ds = load_dataset(source, config, split=split)
    dataset_name = "gsm8k_test" if split == "test" else f"gsm8k_{split}"
    return [
        {
            "question_id": f"gsm8k-{split}-{idx:04d}",
            "dataset": dataset_name,
            "split": split,
            "problem": ex["question"],
            "answer": gsm8k_gold(ex["answer"]),
            "difficulty": None,
            "subject": None,
        }
        for idx, ex in enumerate(ds)
    ]


def load_math500_hf(source: str = "HuggingFaceH4/MATH-500", split: str = "test") -> list[dict[str, Any]]:
    """Load MATH-500 evaluation set from Hugging Face datasets."""
    from datasets import load_dataset

    ds = load_dataset(source, split=split)
    return [
        {
            "question_id": f"math500-{ex['unique_id']}",
            "dataset": "math500",
            "split": split,
            "problem": ex["problem"],
            "answer": ex["answer"],
            "difficulty": int(ex["level"]),
            "subject": ex.get("subject"),
        }
        for ex in ds
    ]


def load_math_train_hf(source: str, subjects: Iterable[str]) -> list[dict[str, Any]]:
    """Load Hendrycks MATH training problems across all subjects."""
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    for subject in subjects:
        ds = load_dataset(source, subject, split="train")
        for idx, ex in enumerate(ds):
            lv = _parse_level(ex.get("level"))
            gold = last_boxed(ex.get("solution", ""))
            if lv is None or not gold:
                continue
            rows.append(
                {
                    "question_id": f"mathtrain-{subject}-{idx:05d}",
                    "dataset": "math_train",
                    "split": "train",
                    "problem": ex["problem"],
                    "answer": gold,
                    "difficulty": lv,
                    "subject": subject,
                }
            )
    return rows


def load_gsm_symbolic_hf(
    source: str = "apple/GSM-Symbolic",
    config: str = "main",
    split: str = "test",
    per_template: int = 3,
) -> list[dict[str, Any]]:
    """Load GSM-Symbolic template variants from Hugging Face datasets."""
    from datasets import load_dataset

    ds = load_dataset(source, config, split=split)
    counts: dict[Any, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    for ex in ds:
        tid = ex.get("id", ex.get("original_id"))
        if counts[tid] >= per_template:
            continue
        counts[tid] += 1
        rows.append(
            {
                "question_id": f"gsmsym-{tid}-{ex.get('instance', counts[tid])}",
                "dataset": "gsm_symbolic",
                "split": split,
                "problem": ex.get("question", ex.get("problem")),
                "answer": gsm8k_gold(str(ex.get("answer", ex.get("final_answer", "")))),
                "difficulty": None,
                "subject": None,
                "original_id": ex.get("original_id"),
            }
        )
    return rows


def write_problems_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Write problem dicts to JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def read_problems_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read problem dicts from JSONL."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
