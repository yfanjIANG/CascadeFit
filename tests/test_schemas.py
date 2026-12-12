"""Schema round-trip serialization and strict validation tests."""

from __future__ import annotations

import math

import pytest

from cascade.schemas import (
    GenerationRecord,
    GradeRecord,
    LogprobStats,
    RunMetadata,
    from_jsonl,
    to_jsonl,
)


def _sample_run_metadata() -> RunMetadata:
    return RunMetadata(
        run_id="run-20261211-001",
        git_sha="abcdef1234567890",
        dataset="math500",
        split="test",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="775b11afaf83e0dc75bd5abaf90133e47b3ec082",
        vllm_version="0.34.0",
        torch_version="2.14.0",
        seed=17,
        serving_concurrency=16,
        enable_prefix_caching=True,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=2048,
        logprobs_k=5,
    )


def _sample_logprob_stats() -> LogprobStats:
    return LogprobStats(
        n_tokens=128,
        mean_logprob=-0.18,
        sum_logprob=-23.04,
        min_logprob=-3.45,
        p05_logprob=-1.20,
        p10_logprob=-0.75,
        bottom10_window_conf=-0.62,
        min_window_conf=-0.95,
        tail32_mean_logprob=-0.12,
        mean_entropy=0.25,
        max_entropy=2.10,
        p90_entropy=0.80,
        mean_margin=1.85,
        p10_margin=0.40,
    )


def test_jsonl_roundtrip_for_all_schemas(tmp_path):
    meta = _sample_run_metadata()
    meta_path = to_jsonl(tmp_path / "meta.jsonl", [meta])
    assert from_jsonl(meta_path, RunMetadata) == [meta]

    gen_with_lp = GenerationRecord(
        question_id="math500-test/algebra/1.json",
        dataset="math500",
        split="test",
        difficulty=3,
        sample_idx=0,
        prompt_tokens=84,
        completion_tokens=128,
        finish_reason="stop",
        raw_text="Step 1 ... \\boxed{42}",
        logprob_stats=_sample_logprob_stats(),
        ttft_ms=18.5,
        e2e_latency_ms=420.0,
        wave_id=0,
    )
    gen_no_lp = GenerationRecord(
        question_id="math500-test/algebra/2.json",
        dataset="math500",
        split="test",
        difficulty=None,
        sample_idx=1,
        prompt_tokens=90,
        completion_tokens=2048,
        finish_reason="length",
        raw_text="Looping...",
        logprob_stats=None,
        ttft_ms=None,
        e2e_latency_ms=None,
        wave_id=None,
    )
    gen_path = to_jsonl(tmp_path / "gen.jsonl", [gen_with_lp, gen_no_lp])
    assert from_jsonl(gen_path, GenerationRecord) == [gen_with_lp, gen_no_lp]

    grades = [
        GradeRecord(
            question_id="math500-test/algebra/1.json",
            sample_idx=0,
            pred="42",
            gold="42",
            extraction_method="boxed",
            grade_method="string",
            is_truncated=False,
            extracted_correct=True,
            strict_correct=True,
        ),
        GradeRecord(
            question_id="math500-test/algebra/2.json",
            sample_idx=1,
            pred="42",
            gold="42",
            extraction_method="boxed",
            grade_method="string",
            is_truncated=True,
            extracted_correct=True,
            strict_correct=False,
        ),
    ]
    grade_path = to_jsonl(tmp_path / "grade.jsonl", grades)
    assert from_jsonl(grade_path, GradeRecord) == grades


def test_schema_validation_rejects_missing_or_invalid_fields(tmp_path):
    # Missing required field
    bad_meta = _sample_run_metadata().to_dict()
    del bad_meta["git_sha"]
    with pytest.raises(ValueError, match="missing required fields"):
        RunMetadata.from_dict(bad_meta)

    # Extra unknown field
    extra_meta = _sample_run_metadata().to_dict()
    extra_meta["unexpected"] = 1
    with pytest.raises(ValueError, match="unexpected fields"):
        RunMetadata.from_dict(extra_meta)

    # Invalid finish_reason enum
    with pytest.raises(ValueError, match="finish_reason"):
        GenerationRecord(
            question_id="q1",
            dataset="math500",
            split="test",
            difficulty=1,
            sample_idx=0,
            prompt_tokens=10,
            completion_tokens=10,
            finish_reason="invalid_enum",
            raw_text="hi",
            logprob_stats=None,
            ttft_ms=None,
            e2e_latency_ms=None,
            wave_id=None,
        )

    # Negative tokens
    with pytest.raises(ValueError, match="prompt_tokens"):
        GenerationRecord(
            question_id="q1",
            dataset="math500",
            split="test",
            difficulty=1,
            sample_idx=0,
            prompt_tokens=-5,
            completion_tokens=10,
            finish_reason="stop",
            raw_text="hi",
            logprob_stats=None,
            ttft_ms=None,
            e2e_latency_ms=None,
            wave_id=None,
        )

    # Non-finite logprob stats
    bad_lp = _sample_logprob_stats().to_dict()
    bad_lp["mean_entropy"] = math.nan
    with pytest.raises(ValueError, match="mean_entropy"):
        LogprobStats.from_dict(bad_lp)

    # Inconsistent truncated grade record
    with pytest.raises(ValueError, match="strict_correct must be False"):
        GradeRecord(
            question_id="q1",
            sample_idx=0,
            pred="42",
            gold="42",
            extraction_method="boxed",
            grade_method="string",
            is_truncated=True,
            extracted_correct=True,
            strict_correct=True,
        )

    # Corrupt JSONL line rejected with line number
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text('{"question_id": "q1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt.jsonl:1"):
        from_jsonl(corrupt, GradeRecord)
