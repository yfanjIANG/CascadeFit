"""Iso-concurrency L4 serving benchmark schema, validation, and measured-USD cost model."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_SERVING_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "serving_l4.yaml"

VALID_REGIMES = frozenset({"two_stage_batched", "colocated_vram"})
VALID_DECODE_MODES = frozenset({"greedy", "sample4"})
VALID_PRICING_TIERS = frozenset({"ondemand", "spot"})

MEASURED_AXIS_TO_REGIME: dict[str, str] = {
    "measured_usd_two_stage": "two_stage_batched",
    "measured_usd_colocated": "colocated_vram",
}


def load_serving_config(path: str | Path = DEFAULT_SERVING_CONFIG) -> dict[str, Any]:
    """Load declarative L4 serving benchmark specification from YAML."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "hardware" not in data or "protocol" not in data or "regimes" not in data:
        raise ValueError(f"Invalid serving config at {cfg_path}")
    return data


def _require_pos_float(name: str, val: Any, *, allow_zero: bool = False) -> float:
    if type(val) not in (int, float) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")
    elif val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    return float(val)


def _require_pos_int(name: str, val: Any, *, allow_zero: bool = False) -> int:
    if type(val) is not int or (val < 0 if allow_zero else val <= 0):
        raise ValueError(f"{name} must be a valid integer, got {val!r}")
    return int(val)


@dataclass(frozen=True)
class ServingRunResult:
    """Validated steady-state & cold-start telemetry for one (regime, model, decode_mode) cell."""

    regime: str
    model_key: str
    decode_mode: str
    k_samples: int
    serving_concurrency: int
    gpu_memory_utilization: float
    cold_load_s: float
    warmup_s: float
    steady_state_s_runs: tuple[float, ...]
    steady_state_s_mean: float
    steady_state_s_std: float
    total_prompt_tokens: int
    total_completion_tokens: int
    out_tok_per_s_mean: float
    out_tok_per_s_std: float
    usd_per_1m_out_tokens: float
    usd_per_question_mean: float

    def __post_init__(self) -> None:
        if self.regime not in VALID_REGIMES:
            raise ValueError(f"regime must be in {sorted(VALID_REGIMES)}, got {self.regime!r}")
        if not isinstance(self.model_key, str) or not self.model_key.strip():
            raise ValueError(f"model_key must be non-empty str, got {self.model_key!r}")
        if self.decode_mode not in VALID_DECODE_MODES:
            raise ValueError(f"decode_mode must be in {sorted(VALID_DECODE_MODES)}, got {self.decode_mode!r}")
        _require_pos_int("k_samples", self.k_samples)
        _require_pos_int("serving_concurrency", self.serving_concurrency)
        u = _require_pos_float("gpu_memory_utilization", self.gpu_memory_utilization)
        if u > 1.0:
            raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {u!r}")
        _require_pos_float("cold_load_s", self.cold_load_s, allow_zero=True)
        _require_pos_float("warmup_s", self.warmup_s, allow_zero=True)
        if not self.steady_state_s_runs:
            raise ValueError("steady_state_s_runs must be non-empty")
        for idx, s in enumerate(self.steady_state_s_runs):
            _require_pos_float(f"steady_state_s_runs[{idx}]", s)
        _require_pos_float("steady_state_s_mean", self.steady_state_s_mean)
        _require_pos_float("steady_state_s_std", self.steady_state_s_std, allow_zero=True)
        _require_pos_int("total_prompt_tokens", self.total_prompt_tokens, allow_zero=True)
        _require_pos_int("total_completion_tokens", self.total_completion_tokens)
        _require_pos_float("out_tok_per_s_mean", self.out_tok_per_s_mean)
        _require_pos_float("out_tok_per_s_std", self.out_tok_per_s_std, allow_zero=True)
        _require_pos_float("usd_per_1m_out_tokens", self.usd_per_1m_out_tokens)
        _require_pos_float("usd_per_question_mean", self.usd_per_question_mean)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["steady_state_s_runs"] = list(self.steady_state_s_runs)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServingRunResult:
        if not isinstance(data, dict):
            raise ValueError("ServingRunResult expects a dict")
        copied = dict(data)
        if "steady_state_s_runs" in copied:
            copied["steady_state_s_runs"] = tuple(float(x) for x in copied["steady_state_s_runs"])
        return cls(**copied)


def compute_colocation_summary(results: Sequence[ServingRunResult]) -> dict[str, dict[str, float]]:
    """Quantify throughput drop (%) and per-question USD tax (%) from VRAM co-location."""
    by_key: dict[tuple[str, str], dict[str, ServingRunResult]] = {}
    for res in results:
        by_key.setdefault((res.model_key, res.decode_mode), {})[res.regime] = res

    summary: dict[str, dict[str, float]] = {}
    for (model_key, decode_mode), pair in sorted(by_key.items()):
        if "two_stage_batched" not in pair or "colocated_vram" not in pair:
            continue
        ts = pair["two_stage_batched"]
        co = pair["colocated_vram"]
        drop_pct = 100.0 * (1.0 - co.out_tok_per_s_mean / ts.out_tok_per_s_mean)
        usd_inc_pct = 100.0 * (co.usd_per_question_mean / ts.usd_per_question_mean - 1.0)
        summary[f"{model_key}_{decode_mode}"] = {
            "two_stage_out_tok_per_s": ts.out_tok_per_s_mean,
            "colocated_out_tok_per_s": co.out_tok_per_s_mean,
            "throughput_drop_pct": float(drop_pct),
            "two_stage_usd_per_question": ts.usd_per_question_mean,
            "colocated_usd_per_question": co.usd_per_question_mean,
            "usd_per_question_increase_pct": float(usd_inc_pct),
            "two_stage_cold_load_s": ts.cold_load_s,
            "colocated_cold_load_s": co.cold_load_s,
        }
    return summary


@dataclass(frozen=True)
class ServingBenchmarkArtifact:
    """Complete iso-concurrency L4 serving benchmark artifact with strict invariant validation."""

    metadata: dict[str, Any]
    results: tuple[ServingRunResult, ...]
    colocation_summary: dict[str, dict[str, float]]

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")
        required_meta = (
            "git_sha",
            "gpu_name",
            "machine_type",
            "vllm_version",
            "hourly_usd_ondemand",
            "hourly_usd_spot",
            "serving_concurrency",
            "timed_questions",
            "repeats",
        )
        missing = [k for k in required_meta if k not in self.metadata]
        if missing:
            raise ValueError(f"ServingBenchmarkArtifact metadata missing required keys: {missing}")

        expected_conc = _require_pos_int("metadata.serving_concurrency", self.metadata["serving_concurrency"])
        _require_pos_int("metadata.timed_questions", self.metadata["timed_questions"])
        _require_pos_int("metadata.repeats", self.metadata["repeats"])
        _require_pos_float("metadata.hourly_usd_ondemand", self.metadata["hourly_usd_ondemand"])
        _require_pos_float("metadata.hourly_usd_spot", self.metadata["hourly_usd_spot"])

        if not self.results:
            raise ValueError("ServingBenchmarkArtifact must contain at least one ServingRunResult")

        seen_cells: set[tuple[str, str, str]] = set()
        for res in self.results:
            if res.serving_concurrency != expected_conc:
                raise ValueError(
                    f"Iso-concurrency invariant violated: {res.regime}/{res.model_key}/{res.decode_mode} "
                    f"used serving_concurrency={res.serving_concurrency}, expected {expected_conc}"
                )
            cell = (res.regime, res.model_key, res.decode_mode)
            if cell in seen_cells:
                raise ValueError(f"Duplicate benchmark cell: {cell}")
            seen_cells.add(cell)

    @classmethod
    def build(
        cls,
        metadata: dict[str, Any],
        results: Sequence[ServingRunResult],
    ) -> ServingBenchmarkArtifact:
        tup = tuple(results)
        return cls(
            metadata=dict(metadata),
            results=tup,
            colocation_summary=compute_colocation_summary(tup),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "results": [r.to_dict() for r in self.results],
            "colocation_summary": self.colocation_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServingBenchmarkArtifact:
        if not isinstance(data, dict) or "metadata" not in data or "results" not in data:
            raise ValueError("ServingBenchmarkArtifact JSON must contain 'metadata' and 'results'")
        results = tuple(ServingRunResult.from_dict(r) for r in data["results"])
        coloc = data.get("colocation_summary")
        if coloc is None:
            coloc = compute_colocation_summary(results)
        return cls(metadata=dict(data["metadata"]), results=results, colocation_summary=coloc)


def save_serving_benchmark(path: str | Path, artifact: ServingBenchmarkArtifact) -> Path:
    """Persist validated `ServingBenchmarkArtifact` to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(artifact.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out


def load_serving_benchmark(path: str | Path) -> ServingBenchmarkArtifact:
    """Load and strictly validate a `ServingBenchmarkArtifact` JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ServingBenchmarkArtifact.from_dict(data)


class ServingCostModel:
    """Deterministic steady-state USD cost ledger derived from iso-concurrency L4 measurements.

    Strictly separates steady-state per-question serving cost from cold-start model loading time.
    """

    def __init__(
        self,
        artifact: ServingBenchmarkArtifact,
        *,
        default_pricing_tier: Optional[str] = None,
    ) -> None:
        self.artifact = artifact
        tier = default_pricing_tier or str(artifact.metadata.get("primary_pricing_tier", "ondemand"))
        if tier not in VALID_PRICING_TIERS:
            raise ValueError(f"pricing_tier must be in {sorted(VALID_PRICING_TIERS)}, got {tier!r}")
        self.default_pricing_tier = tier
        self._by_cell: dict[tuple[str, str, str], ServingRunResult] = {
            (r.regime, r.model_key, r.decode_mode): r for r in artifact.results
        }

    def available_regimes(self) -> set[str]:
        return {r.regime for r in self.artifact.results}

    def hourly_rate(self, pricing_tier: Optional[str] = None) -> float:
        tier = pricing_tier or self.default_pricing_tier
        if tier == "ondemand":
            return float(self.artifact.metadata["hourly_usd_ondemand"])
        if tier == "spot":
            return float(self.artifact.metadata["hourly_usd_spot"])
        raise ValueError(f"Unknown pricing_tier {tier!r}; expected 'ondemand' or 'spot'")

    def get_cell(self, regime: str, model_key: str, decode_mode: str = "greedy") -> ServingRunResult:
        cell = (regime, model_key, decode_mode)
        if cell not in self._by_cell:
            raise KeyError(f"No measured L4 benchmark cell for {cell}; available: {sorted(self._by_cell)}")
        return self._by_cell[cell]

    def steady_state_seconds(
        self,
        model_key: str,
        completion_tokens: int | Iterable[int],
        *,
        regime: str = "two_stage_batched",
        decode_mode: str = "greedy",
    ) -> float:
        """Steady-state GPU seconds for a question (strictly independent of cold_load_s)."""
        if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool):
            total_gen = completion_tokens
        else:
            vals = list(completion_tokens)
            if any(type(v) is not int or v < 0 for v in vals):
                raise ValueError("completion_tokens must contain nonnegative ints")
            total_gen = sum(vals)
        if total_gen < 0:
            raise ValueError(f"completion_tokens must be >= 0, got {total_gen}")
        if total_gen == 0:
            return 0.0
        cell = self.get_cell(regime, model_key, decode_mode)
        return float(total_gen / cell.out_tok_per_s_mean)

    def question_usd(
        self,
        model_key: str,
        completion_tokens: int | Iterable[int],
        *,
        regime: str = "two_stage_batched",
        decode_mode: str = "greedy",
        pricing_tier: Optional[str] = None,
    ) -> float:
        """Steady-state measured USD for one question (excludes cold-start model loading)."""
        sec = self.steady_state_seconds(
            model_key,
            completion_tokens,
            regime=regime,
            decode_mode=decode_mode,
        )
        return float(sec * (self.hourly_rate(pricing_tier) / 3600.0))

    def cold_load_seconds(
        self,
        model_key: str,
        *,
        regime: str = "two_stage_batched",
        decode_mode: str = "greedy",
    ) -> float:
        """Separate cold-start model load duration for deployment amortization analysis."""
        return self.get_cell(regime, model_key, decode_mode).cold_load_s
