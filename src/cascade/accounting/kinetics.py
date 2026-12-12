"""Dense Kinetics effective-FLOPs cost model (arXiv:2506.05333v3) backed by configs/models.yaml.

Implements Section 2, Eqs. (1)-(4), and Appendix D.1, Eq. (10), modeling
generation compute plus KV-cache memory traffic converted into effective FLOPs
via the hardware ridge-point arithmetic intensity.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .flops import DEFAULT_MODELS_CONFIG, load_models_config


class CostProfile(str, Enum):
    AUTHORS_PUBLISHED = "authors_published"
    PHYSICAL_BYTES_SENSITIVITY = "physical_bytes_sensitivity"


@dataclass(frozen=True)
class Architecture:
    model: str
    model_id: str
    parameter_count: int
    non_embedding_params: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    source: str
    revision: str

    def __post_init__(self) -> None:
        for field_name in (
            "parameter_count",
            "non_embedding_params",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "hidden_size",
            "intermediate_size",
            "vocab_size",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def kv_elements_per_token(self) -> int:
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim


def load_l4_intensity(config_path: str | Path = DEFAULT_MODELS_CONFIG) -> float:
    """Compute NVIDIA L4 ridge-point arithmetic intensity (FLOPs / byte) from YAML."""
    hw = load_models_config(config_path)["hardware"]["nvidia_l4"]
    flops_s = hw["dense_bf16_flops_per_second"]
    bw_s = hw["memory_bandwidth_bytes_per_second"]
    if type(flops_s) not in (int, float) or flops_s <= 0:
        raise ValueError(f"Invalid dense_bf16_flops_per_second: {flops_s!r}")
    if type(bw_s) not in (int, float) or bw_s <= 0:
        raise ValueError(f"Invalid memory_bandwidth_bytes_per_second: {bw_s!r}")
    return float(flops_s / bw_s)


def load_architectures(config_path: str | Path = DEFAULT_MODELS_CONFIG) -> dict[str, Architecture]:
    """Load dense model architecture specifications from `configs/models.yaml`."""
    raw = load_models_config(config_path)["models"]
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a non-empty models mapping in config")

    architectures: dict[str, Architecture] = {}
    for model, spec in raw.items():
        revision = spec.get("revision")
        source = spec.get("source")
        model_id = spec.get("model_id")
        if not isinstance(revision, str) or len(revision) != 40 or any(
            ch not in "0123456789abcdef" for ch in revision
        ):
            raise ValueError(f"{model}: expected a 40-char hex checkpoint revision")
        if source != f"https://huggingface.co/{model_id}/blob/main/config.json":
            raise ValueError(f"{model}: unexpected config source {source!r}")
        if (
            spec.get("model_type") != "qwen2"
            or spec.get("torch_dtype") != "bfloat16"
            or spec.get("use_sliding_window") is not False
        ):
            raise ValueError(f"{model}: expected dense BF16 qwen2 architecture")

        arch = Architecture(
            model=model,
            model_id=model_id,
            parameter_count=spec.get("total_params"),
            non_embedding_params=spec.get("non_embedding_params"),
            num_hidden_layers=spec.get("num_layers"),
            num_attention_heads=spec.get("num_heads"),
            num_key_value_heads=spec.get("num_kv_heads"),
            hidden_size=spec.get("hidden_size"),
            intermediate_size=spec.get("intermediate_size"),
            vocab_size=spec.get("vocab_size"),
            source=source,
            revision=revision,
        )
        if "head_dim" in spec and spec["head_dim"] != arch.head_dim:
            raise ValueError(f"{model}: head_dim disagrees with hidden_size // num_heads")
        architectures[model] = arch
    return architectures


@dataclass(frozen=True)
class DenseCost:
    profile: CostProfile
    linear_compute_flops: float
    attention_compute_flops: float
    prompt_kv_eflops: float
    decode_kv_eflops: float

    @property
    def compute_flops(self) -> float:
        return self.linear_compute_flops + self.attention_compute_flops

    @property
    def memory_eflops(self) -> float:
        return self.prompt_kv_eflops + self.decode_kv_eflops

    @property
    def total_eflops(self) -> float:
        return self.compute_flops + self.memory_eflops


def dense_cost_from_moments(
    architecture: Architecture,
    prompt_tokens: int,
    n_trials: int,
    mean_output_tokens: float,
    mean_squared_output_tokens: float,
    *,
    profile: CostProfile | str = CostProfile.AUTHORS_PUBLISHED,
    hardware_intensity: float | None = None,
) -> DenseCost:
    """Score N same-prompt trials from the first two empirical output-length moments."""
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError("prompt_tokens must be a nonnegative integer")
    if type(n_trials) is not int or n_trials <= 0:
        raise ValueError("n_trials must be a positive integer")
    for moment in (mean_output_tokens, mean_squared_output_tokens):
        if type(moment) not in (int, float) or not math.isfinite(moment) or moment < 0:
            raise ValueError("output-length moments must be finite nonnegative numbers")
    squared_mean = mean_output_tokens * mean_output_tokens
    if (mean_output_tokens == 0 and mean_squared_output_tokens != 0) or (
        mean_squared_output_tokens < squared_mean
        and not math.isclose(mean_squared_output_tokens, squared_mean, rel_tol=1e-12)
    ):
        raise ValueError("inconsistent output-length moments")

    resolved_profile = CostProfile(profile)
    intensity = load_l4_intensity() if hardware_intensity is None else float(hardware_intensity)
    kv_size = architecture.kv_elements_per_token
    if resolved_profile is CostProfile.PHYSICAL_BYTES_SENSITIVITY:
        kv_size *= 2
    prompt_kv = 2 * prompt_tokens * mean_output_tokens * kv_size
    decode_kv = n_trials * mean_squared_output_tokens * kv_size
    return DenseCost(
        profile=resolved_profile,
        linear_compute_flops=2 * architecture.parameter_count * n_trials * mean_output_tokens,
        attention_compute_flops=architecture.gqa_ratio * (n_trials * prompt_kv + decode_kv),
        prompt_kv_eflops=intensity * prompt_kv,
        decode_kv_eflops=intensity * decode_kv,
    )


def dense_cost(
    architecture: Architecture,
    prompt_tokens: int,
    output_lengths: Iterable[int],
    *,
    profile: CostProfile | str = CostProfile.AUTHORS_PUBLISHED,
    hardware_intensity: float | None = None,
) -> DenseCost:
    """Score observed trials of one prompt using their empirical length moments."""
    lengths = tuple(output_lengths)
    if not lengths or any(type(length) is not int or length < 0 for length in lengths):
        raise ValueError("output_lengths must contain one or more nonnegative integer token counts")
    n_trials = len(lengths)
    return dense_cost_from_moments(
        architecture,
        prompt_tokens,
        n_trials,
        sum(lengths) / n_trials,
        sum(length * length for length in lengths) / n_trials,
        profile=profile,
        hardware_intensity=hardware_intensity,
    )
