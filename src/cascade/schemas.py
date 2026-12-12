"""Strongly-typed lossless telemetry, generation, and grading schemas."""

from __future__ import annotations

import json
import math
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Optional, TypeVar

VALID_FINISH_REASONS = frozenset({"stop", "length", "abort", "error"})
T = TypeVar("T", "RunMetadata", "LogprobStats", "GenerationRecord", "GradeRecord")


def _require_non_empty_str(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")


def _require_int(name: str, value: Any, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


def _require_bool(name: str, value: Any) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {value!r}")


def _require_finite_float(
    name: str, value: Any, *, minimum: Optional[float] = None, maximum: Optional[float] = None
) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")


def _check_dict_keys(cls: type, data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__} expects a dict, got {type(data).__name__}")
    cls_fields = fields(cls)
    all_names = {f.name for f in cls_fields}
    required_names = {
        f.name for f in cls_fields if f.default is MISSING and f.default_factory is MISSING
    }
    missing = sorted(required_names - set(data))
    extra = sorted(set(data) - all_names)
    if missing:
        raise ValueError(f"{cls.__name__} missing required fields: {missing}")
    if extra:
        raise ValueError(f"{cls.__name__} received unexpected fields: {extra}")
    return data


@dataclass(frozen=True)
class RunMetadata:
    """Immutable execution provenance for a generation or evaluation run."""

    run_id: str
    git_sha: str
    dataset: str
    split: str
    model_id: str
    model_revision: str
    vllm_version: str
    torch_version: str
    seed: int
    serving_concurrency: int
    enable_prefix_caching: bool
    temperature: float
    top_p: float
    max_new_tokens: int
    logprobs_k: int
    gpu_name: Optional[str] = None

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "git_sha",
            "dataset",
            "split",
            "model_id",
            "model_revision",
            "vllm_version",
            "torch_version",
        ):
            _require_non_empty_str(name, getattr(self, name))
        if self.gpu_name is not None:
            _require_non_empty_str("gpu_name", self.gpu_name)
        _require_int("seed", self.seed, minimum=0)
        _require_int("serving_concurrency", self.serving_concurrency, minimum=1)
        _require_bool("enable_prefix_caching", self.enable_prefix_caching)
        _require_finite_float("temperature", self.temperature, minimum=0.0)
        _require_finite_float("top_p", self.top_p, minimum=0.0, maximum=1.0)
        if self.top_p <= 0.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p!r}")
        _require_int("max_new_tokens", self.max_new_tokens, minimum=1)
        _require_int("logprobs_k", self.logprobs_k, minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunMetadata:
        checked = _check_dict_keys(cls, data)
        return cls(**checked)


@dataclass(frozen=True)
class LogprobStats:
    """Single-pass token confidence, local window, entropy, and margin primitives."""

    n_tokens: int
    mean_logprob: float
    sum_logprob: float
    min_logprob: float
    p05_logprob: float
    p10_logprob: float
    bottom10_window_conf: float
    min_window_conf: float
    tail32_mean_logprob: float
    mean_entropy: float
    max_entropy: float
    p90_entropy: float
    mean_margin: float
    p10_margin: float

    def __post_init__(self) -> None:
        _require_int("n_tokens", self.n_tokens, minimum=0)
        for name in (
            "mean_logprob",
            "sum_logprob",
            "min_logprob",
            "p05_logprob",
            "p10_logprob",
            "bottom10_window_conf",
            "min_window_conf",
            "tail32_mean_logprob",
        ):
            _require_finite_float(name, getattr(self, name))
        for name in ("mean_entropy", "max_entropy", "p90_entropy", "mean_margin", "p10_margin"):
            _require_finite_float(name, getattr(self, name), minimum=0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogprobStats:
        checked = _check_dict_keys(cls, data)
        return cls(**checked)


@dataclass(frozen=True)
class GenerationRecord:
    """One model completion record with token counts, latency, and optional logprob stats."""

    question_id: str
    dataset: str
    split: str
    difficulty: Optional[int]
    sample_idx: int
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    raw_text: str
    logprob_stats: Optional[LogprobStats]
    ttft_ms: Optional[float]
    e2e_latency_ms: Optional[float]
    wave_id: Optional[int]

    def __post_init__(self) -> None:
        _require_non_empty_str("question_id", self.question_id)
        _require_non_empty_str("dataset", self.dataset)
        _require_non_empty_str("split", self.split)
        if self.difficulty is not None:
            _require_int("difficulty", self.difficulty, minimum=1)
        _require_int("sample_idx", self.sample_idx, minimum=0)
        _require_int("prompt_tokens", self.prompt_tokens, minimum=0)
        _require_int("completion_tokens", self.completion_tokens, minimum=0)
        if not isinstance(self.finish_reason, str) or self.finish_reason not in VALID_FINISH_REASONS:
            raise ValueError(
                f"finish_reason must be one of {sorted(VALID_FINISH_REASONS)}, got {self.finish_reason!r}"
            )
        if not isinstance(self.raw_text, str):
            raise ValueError(f"raw_text must be a str, got {type(self.raw_text).__name__}")
        if self.logprob_stats is not None and not isinstance(self.logprob_stats, LogprobStats):
            raise ValueError(
                f"logprob_stats must be LogprobStats or None, got {type(self.logprob_stats).__name__}"
            )
        if self.ttft_ms is not None:
            _require_finite_float("ttft_ms", self.ttft_ms, minimum=0.0)
        if self.e2e_latency_ms is not None:
            _require_finite_float("e2e_latency_ms", self.e2e_latency_ms, minimum=0.0)
        if self.wave_id is not None:
            _require_int("wave_id", self.wave_id, minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerationRecord:
        checked = dict(_check_dict_keys(cls, data))
        lp = checked["logprob_stats"]
        if lp is not None and not isinstance(lp, LogprobStats):
            checked["logprob_stats"] = LogprobStats.from_dict(lp)
        return cls(**checked)


@dataclass(frozen=True)
class GradeRecord:
    """Lossless grading output decoupling truncation status from answer equivalence."""

    question_id: str
    sample_idx: int
    pred: Optional[str]
    gold: str
    extraction_method: str
    grade_method: str
    is_truncated: bool
    extracted_correct: bool
    strict_correct: bool

    def __post_init__(self) -> None:
        _require_non_empty_str("question_id", self.question_id)
        _require_int("sample_idx", self.sample_idx, minimum=0)
        if self.pred is not None and not isinstance(self.pred, str):
            raise ValueError(f"pred must be str or None, got {type(self.pred).__name__}")
        if not isinstance(self.gold, str):
            raise ValueError(f"gold must be str, got {type(self.gold).__name__}")
        _require_non_empty_str("extraction_method", self.extraction_method)
        _require_non_empty_str("grade_method", self.grade_method)
        _require_bool("is_truncated", self.is_truncated)
        _require_bool("extracted_correct", self.extracted_correct)
        _require_bool("strict_correct", self.strict_correct)
        if self.is_truncated and self.strict_correct:
            raise ValueError("strict_correct must be False when is_truncated is True")
        if not self.is_truncated and self.strict_correct != self.extracted_correct:
            raise ValueError("strict_correct must equal extracted_correct when is_truncated is False")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GradeRecord:
        checked = _check_dict_keys(cls, data)
        return cls(**checked)


def to_jsonl(path: str | Path, records: Iterable[Any]) -> Path:
    """Serialize validated schema records to JSONL (atomically overwriting target)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            if not hasattr(record, "to_dict"):
                raise ValueError(f"Record of type {type(record).__name__} does not support to_dict()")
            payload = record.to_dict()
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    return out_path


def from_jsonl(path: str | Path, schema_cls: type[T]) -> list[T]:
    """Read and strictly validate JSONL records into `schema_cls` instances."""
    in_path = Path(path)
    records: list[T] = []
    with in_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{in_path}:{line_no}: invalid JSON: {exc}") from exc
            try:
                records.append(schema_cls.from_dict(raw))
            except ValueError as exc:
                raise ValueError(f"{in_path}:{line_no}: {exc}") from exc
    return records
