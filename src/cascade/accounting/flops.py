"""Prefix-caching-aware analytical FLOPs ledger backed by configs/models.yaml."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ..schemas import GenerationRecord

DEFAULT_MODELS_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "models.yaml"


class FlopsMode(str, Enum):
    """Explicit prompt-caching accounting mode (never mixed implicitly)."""

    PREFIX_CACHED = "prefix_cached"
    NAIVE_NO_CACHE = "naive_no_cache"


def load_models_config(path: str | Path = DEFAULT_MODELS_CONFIG) -> dict[str, Any]:
    """Load and validate declarative model and hardware parameters from YAML."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "models" not in data or "hardware" not in data:
        raise ValueError(f"Invalid models config at {cfg_path}")
    return data


def get_non_embedding_params(
    model_key: str,
    *,
    config_path: str | Path = DEFAULT_MODELS_CONFIG,
) -> int:
    """Return exact non-embedding parameter count N for `model_key` from YAML."""
    # Key by actual contents, not path or mtime. Never cache a mutable config.
    return _parameter_count(model_key, Path(config_path).read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def _parameter_count(model_key: str, contents: str) -> int:
    config = yaml.safe_load(contents)
    if not isinstance(config, dict) or "hardware" not in config or "models" not in config:
        raise ValueError("Invalid models config")
    models = config["models"]
    if model_key not in models:
        raise ValueError(f"Unknown model key {model_key!r}; available: {sorted(models)}")
    n_params = models[model_key].get("non_embedding_params")
    if type(n_params) is not int or n_params <= 0:
        raise ValueError(f"{model_key}: non_embedding_params must be a positive int, got {n_params!r}")
    return n_params


def compute_flops(
    model_key: str,
    prompt_tokens: int,
    completion_tokens: Sequence[int] | Iterable[int],
    *,
    mode: str | FlopsMode = FlopsMode.PREFIX_CACHED,
    config_path: str | Path = DEFAULT_MODELS_CONFIG,
) -> float:
    """Compute analytical forward-pass FLOPs for k completions sharing one prompt.

    Modes:
      - `prefix_cached` (default): `2 * N * (prompt_tokens + sum(completion_tokens))`
      - `naive_no_cache`:          `2 * N * (k * prompt_tokens + sum(completion_tokens))`

    Here `N` is the model's exact non-embedding parameter count from `configs/models.yaml`.
    """
    resolved_mode = FlopsMode(mode)
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError(f"prompt_tokens must be a nonnegative int, got {prompt_tokens!r}")

    gen_lengths = tuple(completion_tokens)
    if not gen_lengths or any(type(t) is not int or t < 0 for t in gen_lengths):
        raise ValueError("completion_tokens must be a non-empty sequence of nonnegative ints")

    n_params = get_non_embedding_params(model_key, config_path=config_path)
    total_gen = sum(gen_lengths)
    if resolved_mode is FlopsMode.PREFIX_CACHED:
        effective_tokens = prompt_tokens + total_gen
    else:
        effective_tokens = len(gen_lengths) * prompt_tokens + total_gen
    return float(2 * n_params * effective_tokens)


def compute_group_flops(
    model_key: str,
    records: Sequence[GenerationRecord],
    *,
    mode: str | FlopsMode = FlopsMode.PREFIX_CACHED,
    config_path: str | Path = DEFAULT_MODELS_CONFIG,
) -> float:
    """Compute FLOPs for a group of `GenerationRecord`s belonging to the same question."""
    if not records:
        raise ValueError("records must be non-empty")
    qids = {r.question_id for r in records}
    if len(qids) != 1:
        raise ValueError(f"Expected records for one question_id, got {sorted(qids)}")
    prompts = {r.prompt_tokens for r in records}
    if len(prompts) != 1:
        raise ValueError(f"Inconsistent prompt_tokens within question group: {sorted(prompts)}")
    return compute_flops(
        model_key,
        records[0].prompt_tokens,
        [r.completion_tokens for r in records],
        mode=mode,
        config_path=config_path,
    )
