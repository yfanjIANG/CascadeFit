"""Unit tests for prefix-cache-aware FLOPs and Kinetics cost accounting."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import yaml

from cascade.accounting.flops import (
    DEFAULT_MODELS_CONFIG,
    FlopsMode,
    compute_flops,
    compute_group_flops,
    get_non_embedding_params,
)
from cascade.accounting.kinetics import (
    CostProfile,
    dense_cost,
    dense_cost_from_moments,
    load_architectures,
    load_l4_intensity,
)
from cascade.schemas import GenerationRecord


def _independent_qwen05_reference(prompt_tokens: int, lengths: list[int], *, kv_factor: int = 1):
    trial_count = len(lengths)
    layer_head_dim = 24 * 64
    compute, memory = [], []
    for length in lengths:
        compute.append(
            trial_count
            * (
                2 * 490_000_000 * length
                + kv_factor * 2 * (2 * prompt_tokens + length) * length * 14 * layer_head_dim
            )
        )
        memory.append(
            kv_factor
            * 2
            * (2 * prompt_tokens + trial_count * length)
            * length
            * 2
            * layer_head_dim
            * Fraction(1210, 3)
        )
    return Fraction(sum(compute), trial_count), Fraction(sum(memory), trial_count)


# ---------------------------------------------------------------------------
# Prefix-caching FLOPs ledger tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_key", ["0.5B", "1.5B", "7B"])
def test_flops_k1_modes_identical(model_key: str):
    cached = compute_flops(model_key, 128, [512], mode=FlopsMode.PREFIX_CACHED)
    naive = compute_flops(model_key, 128, [512], mode=FlopsMode.NAIVE_NO_CACHE)
    n_params = get_non_embedding_params(model_key)
    assert cached == naive == float(2 * n_params * (128 + 512))


@pytest.mark.parametrize("model_key", ["0.5B", "1.5B", "7B"])
def test_flops_k_gt_1_exact_prefix_cache_difference(model_key: str):
    prompt = 150
    completions = [200, 350, 410, 180]
    k = len(completions)
    n_params = get_non_embedding_params(model_key)

    cached = compute_flops(model_key, prompt, completions, mode="prefix_cached")
    naive = compute_flops(model_key, prompt, completions, mode="naive_no_cache")
    expected_diff = float(2 * n_params * (k - 1) * prompt)

    assert naive - cached == pytest.approx(expected_diff, rel=1e-12)
    assert cached == float(2 * n_params * (prompt + sum(completions)))
    assert naive == float(2 * n_params * (k * prompt + sum(completions)))


def test_flops_group_records_and_validation():
    recs = [
        GenerationRecord(
            question_id="q1",
            dataset="math500",
            split="test",
            difficulty=3,
            sample_idx=i,
            prompt_tokens=96,
            completion_tokens=100 + 10 * i,
            finish_reason="stop",
            raw_text="\\boxed{1}",
            logprob_stats=None,
            ttft_ms=10.0,
            e2e_latency_ms=50.0,
            wave_id=0,
        )
        for i in range(4)
    ]
    assert compute_group_flops("1.5B", recs) == compute_flops("1.5B", 96, [100, 110, 120, 130])

    with pytest.raises(ValueError):
        compute_flops("1.5B", 96, [100], mode="unknown_mode")
    with pytest.raises(ValueError):
        compute_flops("1.5B", -1, [100])
    with pytest.raises(ValueError):
        compute_flops("1.5B", 10, [])
    with pytest.raises(ValueError):
        compute_flops("99B", 10, [100])


# ---------------------------------------------------------------------------
# Kinetics cost model tests (backed by configs/models.yaml)
# ---------------------------------------------------------------------------
def test_kinetics_architectures_and_l4_intensity_from_yaml():
    archs = load_architectures()
    expected = {
        "0.5B": (24, 14, 2, 64, 7, 6144, 490_000_000, 357_898_112),
        "1.5B": (28, 12, 2, 128, 6, 14336, 1_540_000_000, 1_310_340_608),
        "7B": (28, 28, 4, 128, 7, 28672, 7_610_000_000, 6_525_621_760),
    }
    for key, spec in expected.items():
        a = archs[key]
        assert (
            a.num_hidden_layers,
            a.num_attention_heads,
            a.num_key_value_heads,
            a.head_dim,
            a.gqa_ratio,
            a.kv_elements_per_token,
            a.parameter_count,
            a.non_embedding_params,
        ) == spec
    assert math.isclose(load_l4_intensity(), float(Fraction(1210, 3)), rel_tol=1e-12)


def test_kinetics_numerical_parity_with_reference():
    model = load_architectures()["0.5B"]
    for profile, factor, expected_total in (
        (CostProfile.AUTHORS_PUBLISHED, 1, 716_706_260_992),
        (CostProfile.PHYSICAL_BYTES_SENSITIVITY, 2, 1_111_972_521_984),
    ):
        compute, memory = _independent_qwen05_reference(75, [328], kv_factor=factor)
        assert compute + memory == expected_total
        cost = dense_cost(model, 75, [328], profile=profile)
        assert math.isclose(cost.compute_flops, float(compute), rel_tol=1e-12)
        assert math.isclose(cost.memory_eflops, float(memory), rel_tol=1e-12)
        assert math.isclose(cost.total_eflops, float(compute + memory), rel_tol=1e-12)


def test_kinetics_shared_prompt_kv_and_monotonicity():
    model = load_architectures()["0.5B"]
    one = dense_cost(model, 75, [328])
    two = dense_cost(model, 75, [328, 328])
    assert two.prompt_kv_eflops == one.prompt_kv_eflops
    assert two.decode_kv_eflops == pytest.approx(2 * one.decode_kv_eflops, rel=1e-12)
    assert two.compute_flops == pytest.approx(2 * one.compute_flops, rel=1e-12)

    # Longer outputs and higher length variance strictly increase cost
    short = dense_cost(model, 75, [100, 100])
    longer = dense_cost(model, 75, [200, 200])
    varied = dense_cost(model, 75, [100, 300])
    assert short.total_eflops < longer.total_eflops < varied.total_eflops

    # Equivalent moments call
    assert varied == dense_cost_from_moments(model, 75, 2, 200, 50_000)


def test_kinetics_rejects_invalid_yaml_and_inputs(tmp_path):
    raw = yaml.safe_load(DEFAULT_MODELS_CONFIG.read_text(encoding="utf-8"))
    raw["models"]["0.5B"]["head_dim"] = 999
    bad_cfg = tmp_path / "bad_models.yaml"
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="head_dim"):
        load_architectures(bad_cfg)

    model = load_architectures()["0.5B"]
    with pytest.raises(ValueError):
        dense_cost(model, -1, [10])
    with pytest.raises(ValueError):
        dense_cost(model, 10, [])
    with pytest.raises(ValueError):
        dense_cost(model, 10, [10], profile="invalid")
