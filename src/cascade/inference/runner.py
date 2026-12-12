"""Lossless, crash-resumable inference runners (strictly lazy-loaded VLLMRunner & MockRunner)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from ..accounting.flops import DEFAULT_MODELS_CONFIG, load_models_config
from ..data.prompts import build_chat_prompt
from ..schemas import GenerationRecord, RunMetadata
from .logprobs import (
    TokenSignal,
    append_traces_gz,
    compute_token_signals,
    make_trace_record,
    summarize_logprobs,
)

DEFAULT_INFERENCE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "inference.yaml"


@dataclass(frozen=True)
class ResolvedRunConfig:
    """Merged declarative run configuration combined with model metadata."""

    run_name: str
    group: str
    model_key: str
    model_id: str
    model_revision: str
    dataset: str
    split: str
    temperature: float
    top_p: float
    k: int
    max_new_tokens: int
    max_model_len: int
    gpu_memory_utilization: float
    seed: int
    enable_prefix_caching: bool
    logprobs_k: int
    serving_concurrency: int
    window_size: int


def load_inference_config(path: str | Path = DEFAULT_INFERENCE_CONFIG) -> dict[str, Any]:
    """Load `configs/inference.yaml` and validate required sections."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "defaults" not in data or "runs" not in data:
        raise ValueError(f"Invalid inference config at {cfg_path}")
    return data


def resolve_run_config(
    run_name: str,
    *,
    inference_config_path: str | Path = DEFAULT_INFERENCE_CONFIG,
    models_config_path: str | Path = DEFAULT_MODELS_CONFIG,
) -> ResolvedRunConfig:
    """Resolve one named run preset against `configs/inference.yaml` and `configs/models.yaml`."""
    inf_cfg = load_inference_config(inference_config_path)
    runs = inf_cfg["runs"]
    if run_name not in runs:
        raise ValueError(f"Unknown run_name {run_name!r}; available: {sorted(runs)}")

    defaults = inf_cfg["defaults"]
    entry = runs[run_name]
    models = load_models_config(models_config_path)["models"]
    model_key = str(entry["model"])
    if model_key not in models:
        raise ValueError(f"Run {run_name!r} references unknown model {model_key!r}")
    model_spec = models[model_key]

    return ResolvedRunConfig(
        run_name=run_name,
        group=str(entry["group"]),
        model_key=model_key,
        model_id=str(model_spec["model_id"]),
        model_revision=str(model_spec["revision"]),
        dataset=str(entry["dataset"]),
        split=str(entry["split"]),
        temperature=float(entry["temperature"]),
        top_p=float(entry["top_p"]),
        k=int(entry["k"]),
        max_new_tokens=int(entry.get("max_new_tokens", defaults["max_new_tokens"])),
        max_model_len=int(entry.get("max_model_len", defaults.get("max_model_len", 4096))),
        gpu_memory_utilization=float(
            entry.get("gpu_memory_utilization", defaults.get("gpu_memory_utilization", 0.90))
        ),
        seed=int(entry.get("seed", defaults["seed"])),
        enable_prefix_caching=bool(entry.get("enable_prefix_caching", defaults["enable_prefix_caching"])),
        logprobs_k=int(entry.get("logprobs_k", defaults["logprobs_k"])),
        serving_concurrency=int(entry.get("serving_concurrency", defaults["serving_concurrency"])),
        window_size=int(entry.get("window_size", defaults["window_size"])),
    )


def _detect_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown"


def _detect_gpu_name() -> Optional[str]:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        line = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
        return line or None
    except Exception:
        return None


def _load_completed_keys_and_repair_tail(generations_path: Path) -> set[tuple[str, int]]:
    """Load valid completed `(question_id, sample_idx)` keys, truncating any partial tail line."""
    if not generations_path.exists():
        return set()

    done: set[tuple[str, int]] = set()
    valid_end_offset = 0
    with generations_path.open("r+b") as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # Trailing partial line from an interrupted write
                break
            stripped = line.strip()
            if not stripped:
                valid_end_offset = stream.tell()
                continue
            try:
                raw = json.loads(stripped.decode("utf-8"))
                rec = GenerationRecord.from_dict(raw)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                # Corrupt or truncated JSON line at tail: stop and repair
                break
            done.add((rec.question_id, rec.sample_idx))
            valid_end_offset = stream.tell()
        if stream.tell() > valid_end_offset:
            stream.truncate(valid_end_offset)
    return done


def _append_generation_records(path: Path, records: Sequence[GenerationRecord]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


class BaseRunner(ABC):
    """Abstract wave-based, crash-resumable inference runner."""

    def __init__(
        self,
        run_config: ResolvedRunConfig,
        output_dir: str | Path,
        *,
        resume: bool = True,
    ) -> None:
        self.run_config = run_config
        self.output_dir = Path(output_dir)
        self.resume = resume

    @property
    def metadata_path(self) -> Path:
        return self.output_dir / "metadata.json"

    @property
    def generations_path(self) -> Path:
        return self.output_dir / "generations.jsonl"

    @property
    def traces_path(self) -> Path:
        return self.output_dir / "traces.jsonl.gz"

    @abstractmethod
    def build_metadata(self) -> RunMetadata:
        """Return validated `RunMetadata` for this backend."""

    @abstractmethod
    def run_wave(
        self,
        wave_id: int,
        wave_items: Sequence[tuple[dict[str, Any], list[int]]],
    ) -> tuple[list[GenerationRecord], list[dict[str, Any]]]:
        """Execute one concurrency wave and return `(generation_records, trace_records)`."""

    def run(self, questions: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Run inference over `questions` with crash-safe wave flushing and resume."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not self.resume:
            for artifact in (self.generations_path, self.traces_path, self.metadata_path):
                if artifact.exists():
                    artifact.unlink()

        metadata = self.build_metadata()
        self.metadata_path.write_text(
            json.dumps(metadata.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        done_keys = _load_completed_keys_and_repair_tail(self.generations_path) if self.resume else set()
        concurrency = self.run_config.serving_concurrency
        k = self.run_config.k

        total_generated = 0
        waves_executed = 0

        # Partition on the full question list so wave_id stays invariant across crash-resume.
        for wave_id, start in enumerate(range(0, len(questions), concurrency)):
            batch = questions[start : start + concurrency]
            pending_in_wave: list[tuple[dict[str, Any], list[int]]] = []
            for q in batch:
                qid = str(q.get("question_id") or q["problem_id"])
                missing_idxs = [s_idx for s_idx in range(k) if (qid, s_idx) not in done_keys]
                if missing_idxs:
                    pending_in_wave.append((q, missing_idxs))

            if not pending_in_wave:
                continue

            gen_records, trace_records = self.run_wave(wave_id, pending_in_wave)
            _append_generation_records(self.generations_path, gen_records)
            append_traces_gz(self.traces_path, trace_records, decimals=3)
            for rec in gen_records:
                done_keys.add((rec.question_id, rec.sample_idx))
            total_generated += len(gen_records)
            waves_executed += 1

        return {
            "run_name": self.run_config.run_name,
            "output_dir": str(self.output_dir),
            "total_questions": len(questions),
            "k": k,
            "newly_generated": total_generated,
            "total_completed": len(done_keys),
            "waves_executed": waves_executed,
        }


class MockRunner(BaseRunner):
    """Deterministic CPU backend for end-to-end testing and crash-resume verification."""

    _BASE_ACC = {"0.5B": 0.40, "1.5B": 0.62, "7B": 0.82}

    def __init__(
        self,
        run_config: ResolvedRunConfig,
        output_dir: str | Path,
        *,
        resume: bool = True,
        fail_after: Optional[int] = None,
    ) -> None:
        super().__init__(run_config, output_dir, resume=resume)
        self.fail_after = fail_after
        self._questions_emitted = 0

    def build_metadata(self) -> RunMetadata:
        cfg = self.run_config
        return RunMetadata(
            run_id=cfg.run_name,
            git_sha=_detect_git_sha(),
            dataset=cfg.dataset,
            split=cfg.split,
            model_id=cfg.model_id,
            model_revision=cfg.model_revision,
            vllm_version="mock",
            torch_version="mock",
            seed=cfg.seed,
            serving_concurrency=cfg.serving_concurrency,
            enable_prefix_caching=cfg.enable_prefix_caching,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            logprobs_k=cfg.logprobs_k,
            gpu_name="cpu-mock",
        )

    def _synthesize_sample(
        self,
        question: dict[str, Any],
        sample_idx: int,
        wave_id: int,
    ) -> tuple[GenerationRecord, dict[str, Any]]:
        cfg = self.run_config
        qid = str(question.get("question_id") or question["problem_id"])
        seed_material = (
            f"{cfg.seed}|{cfg.model_key}|{cfg.temperature}|{cfg.top_p}|{qid}|{sample_idx}"
        )
        digest = hashlib.sha256(seed_material.encode("utf-8")).hexdigest()
        rng = random.Random(int(digest[:16], 16))

        difficulty = question.get("difficulty")
        if difficulty is None:
            difficulty = question.get("level")
        diff_int = int(difficulty) if difficulty is not None else None

        base_p = self._BASE_ACC.get(cfg.model_key, 0.55)
        level_val = diff_int if diff_int is not None else 2
        logit = math.log(base_p / (1.0 - base_p)) + 0.55 * (3 - level_val)
        p_correct = 1.0 / (1.0 + math.exp(-logit))

        is_truncated = rng.random() < 0.08
        is_correct = rng.random() < p_correct
        gold = str(question.get("answer", "42"))

        if is_truncated:
            n_tokens = min(cfg.max_new_tokens, 64)
            finish_reason = "length"
            # Occasionally emit the gold answer before looping to test decoupled truncation
            if is_correct:
                raw_text = f"Step 1: compute carefully. \\boxed{{{gold}}} Wait let me verify..." * 2
            else:
                raw_text = "Step 1: expanding terms repeatedly without finishing..."
        else:
            n_tokens = rng.randint(18, 48)
            finish_reason = "stop"
            if is_correct:
                ans = gold
            else:
                wrong_val = rng.randint(1, 5) * 13 + 7
                ans = str(wrong_val) if str(wrong_val) != gold else str(wrong_val + 1)
            raw_text = f"Step 1: analyze the problem.\nStep 2: simplify.\nFinal answer: $\\boxed{{{ans}}}$."

        # Synthesize valid top-k logprobs (higher confidence when correct & non-truncated)
        top_k = max(1, cfg.logprobs_k)
        step_logprobs: list[list[float]] = []
        chosen_lps: list[float] = []
        base_sharpness = 2.8 if (is_correct and not is_truncated) else 0.9
        for _ in range(n_tokens):
            raw_scores = [rng.gauss(0.0, 0.6) for _ in range(top_k)]
            raw_scores[0] = max(raw_scores) + abs(rng.gauss(base_sharpness, 0.4))
            # Convert to valid log-probabilities via log-softmax (guaranteed <= 0)
            m = max(raw_scores)
            exps = [math.exp(x - m) for x in raw_scores]
            log_z = m + math.log(sum(exps))
            lps = sorted([x - log_z for x in raw_scores], reverse=True)
            step_logprobs.append(lps)
            chosen_lps.append(lps[0])

        signals = compute_token_signals(step_logprobs, chosen_logprobs=chosen_lps)
        lp_stats = summarize_logprobs(signals, window_size=cfg.window_size)
        prompt_tokens = 32 + max(1, len(str(question.get("problem", ""))) // 4)

        record = GenerationRecord(
            question_id=qid,
            dataset=cfg.dataset,
            split=cfg.split,
            difficulty=diff_int,
            sample_idx=sample_idx,
            prompt_tokens=prompt_tokens,
            completion_tokens=n_tokens,
            finish_reason=finish_reason,
            raw_text=raw_text,
            logprob_stats=lp_stats,
            ttft_ms=round(5.0 + 0.05 * prompt_tokens, 3),
            e2e_latency_ms=round(10.0 + 1.5 * n_tokens, 3),
            wave_id=wave_id,
        )
        trace = make_trace_record(qid, sample_idx, signals, decimals=3)
        return record, trace

    def run_wave(
        self,
        wave_id: int,
        wave_items: Sequence[tuple[dict[str, Any], list[int]]],
    ) -> tuple[list[GenerationRecord], list[dict[str, Any]]]:
        gen_records: list[GenerationRecord] = []
        trace_records: list[dict[str, Any]] = []
        for q, missing_idxs in wave_items:
            if self.fail_after is not None and self._questions_emitted >= self.fail_after:
                # Flush what was already produced before raising so mid-wave crash is realistic
                _append_generation_records(self.generations_path, gen_records)
                append_traces_gz(self.traces_path, trace_records, decimals=3)
                raise RuntimeError(f"Simulated crash after {self._questions_emitted} questions")
            for s_idx in missing_idxs:
                rec, trace = self._synthesize_sample(q, s_idx, wave_id)
                gen_records.append(rec)
                trace_records.append(trace)
            self._questions_emitted += 1
        return gen_records, trace_records


def _probe_hf_revision(model_id: str, configured_revision: Optional[str]) -> str:
    """Resolve exact Hugging Face revision hash from local cache or explicit pin."""
    if configured_revision and len(configured_revision) == 40:
        return configured_revision
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_id, filename="config.json")
        if isinstance(cached, str):
            parts = Path(cached).parts
            if "snapshots" in parts:
                idx = parts.index("snapshots")
                if idx + 1 < len(parts):
                    return parts[idx + 1]
    except Exception:
        pass
    return "unknown"


def _extract_vllm_step_logprobs(
    completion_logprobs: Any,
    token_ids: Sequence[int],
) -> tuple[list[list[float]], list[float]]:
    """Extract per-step top-k logprobs and chosen-token logprobs from a vLLM CompletionOutput."""
    if not completion_logprobs:
        return [], []
    step_lps: list[list[float]] = []
    chosen_lps: list[float] = []
    for pos, lp_dict in enumerate(completion_logprobs):
        if not lp_dict:
            continue
        vals: list[float] = []
        chosen_val: Optional[float] = None
        chosen_tid = token_ids[pos] if pos < len(token_ids) else None
        for tid, lp_obj in lp_dict.items():
            val = float(lp_obj.logprob if hasattr(lp_obj, "logprob") else lp_obj)
            vals.append(val)
            if chosen_tid is not None and tid == chosen_tid:
                chosen_val = val
        if not vals:
            continue
        vals.sort(reverse=True)
        step_lps.append(vals)
        chosen_lps.append(vals[0] if chosen_val is None else chosen_val)
    return step_lps, chosen_lps


class VLLMRunner(BaseRunner):
    """Real GPU inference runner using strictly lazy-imported vLLM and PyTorch."""

    def __init__(
        self,
        run_config: ResolvedRunConfig,
        output_dir: str | Path,
        *,
        resume: bool = True,
        gpu_memory_utilization: Optional[float] = None,
        enforce_eager: bool = False,
        max_num_seqs: Optional[int] = None,
        capture_sizes: Optional[list[int]] = None,
        fingerprint_tokens: bool = False,
    ) -> None:
        super().__init__(run_config, output_dir, resume=resume)
        self.gpu_memory_utilization = (
            run_config.gpu_memory_utilization
            if gpu_memory_utilization is None
            else float(gpu_memory_utilization)
        )
        self.enforce_eager = enforce_eager
        self.max_num_seqs = max_num_seqs
        self.capture_sizes = capture_sizes
        self.fingerprint_tokens = fingerprint_tokens
        self.last_hashes: dict[tuple[str, int], str] = {}
        self._llm: Any = None
        self._tokenizer: Any = None
        self._vllm_version: str = "unknown"
        self._torch_version: str = "unknown"
        self._resolved_revision: str = _probe_hf_revision(
            run_config.model_id, run_config.model_revision
        )

    def _ensure_engine(self) -> None:
        if self._llm is not None:
            return
        # Strictly lazy imports so CPU-only environments never require vLLM/torch
        import torch
        import vllm
        from vllm import LLM

        self._vllm_version = getattr(vllm, "__version__", "unknown")
        self._torch_version = getattr(torch, "__version__", "unknown")
        cfg = self.run_config
        options: dict[str, Any] = {}
        if self.max_num_seqs is not None:
            options["max_num_seqs"] = self.max_num_seqs
        if self.capture_sizes:
            options["compilation_config"] = {"cudagraph_capture_sizes": self.capture_sizes}
        self._llm = LLM(
            **options,
            model=cfg.model_id,
            revision=None if self._resolved_revision == "unknown" else self._resolved_revision,
            dtype="bfloat16",
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            seed=cfg.seed,
            enforce_eager=self.enforce_eager,
            enable_prefix_caching=cfg.enable_prefix_caching,
        )
        self._tokenizer = self._llm.get_tokenizer()

    def build_metadata(self) -> RunMetadata:
        self._ensure_engine()
        cfg = self.run_config
        return RunMetadata(
            run_id=cfg.run_name,
            git_sha=_detect_git_sha(),
            dataset=cfg.dataset,
            split=cfg.split,
            model_id=cfg.model_id,
            model_revision=self._resolved_revision,
            vllm_version=self._vllm_version,
            torch_version=self._torch_version,
            seed=cfg.seed,
            serving_concurrency=cfg.serving_concurrency,
            enable_prefix_caching=cfg.enable_prefix_caching,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            logprobs_k=cfg.logprobs_k,
            gpu_name=_detect_gpu_name(),
        )

    def run_wave(
        self,
        wave_id: int,
        wave_items: Sequence[tuple[dict[str, Any], list[int]]],
    ) -> tuple[list[GenerationRecord], list[dict[str, Any]]]:
        self._ensure_engine()
        from vllm import SamplingParams

        cfg = self.run_config
        prompts = [build_chat_prompt(q["problem"], self._tokenizer) for q, _ in wave_items]
        params = SamplingParams(
            n=cfg.k,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_new_tokens,
            logprobs=cfg.logprobs_k if cfg.logprobs_k > 0 else None,
            seed=cfg.seed,
        )

        t0 = time.perf_counter()
        self.last_hashes.clear()
        outputs = self._llm.generate(prompts, params, use_tqdm=not self.fingerprint_tokens)
        wave_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_records: list[GenerationRecord] = []
        trace_records: list[dict[str, Any]] = []
        for (q, missing_idxs), req_out in zip(wave_items, outputs):
            qid = str(q.get("question_id") or q["problem_id"])
            difficulty = q.get("difficulty") if q.get("difficulty") is not None else q.get("level")
            diff_int = int(difficulty) if difficulty is not None else None
            prompt_tokens = len(req_out.prompt_token_ids)

            metrics = getattr(req_out, "metrics", None)
            ttft_ms: Optional[float] = None
            e2e_ms: Optional[float] = wave_elapsed_ms
            if metrics is not None:
                arr = getattr(metrics, "arrival_time", None)
                ftt = getattr(metrics, "first_token_time", None)
                fin = getattr(metrics, "finished_time", None)
                if arr is not None and ftt is not None and ftt >= arr:
                    ttft_ms = float((ftt - arr) * 1000.0)
                if arr is not None and fin is not None and fin >= arr:
                    e2e_ms = float((fin - arr) * 1000.0)

            missing_set = set(missing_idxs)
            for s_idx, comp in enumerate(req_out.outputs):
                if s_idx not in missing_set:
                    continue
                if self.fingerprint_tokens:
                    encoded = json.dumps(list(comp.token_ids), separators=(",", ":")).encode()
                    self.last_hashes[qid, s_idx] = hashlib.sha256(encoded).hexdigest()
                step_lps, chosen_lps = _extract_vllm_step_logprobs(
                    getattr(comp, "logprobs", None),
                    getattr(comp, "token_ids", ()),
                )
                signals: list[TokenSignal] = (
                    compute_token_signals(step_lps, chosen_logprobs=chosen_lps) if step_lps else []
                )
                lp_stats = (
                    summarize_logprobs(signals, window_size=cfg.window_size)
                    if cfg.logprobs_k > 0
                    else None
                )
                finish_reason = comp.finish_reason if comp.finish_reason in ("stop", "length", "abort", "error") else "stop"
                rec = GenerationRecord(
                    question_id=qid,
                    dataset=cfg.dataset,
                    split=cfg.split,
                    difficulty=diff_int,
                    sample_idx=s_idx,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(comp.token_ids),
                    finish_reason=finish_reason,
                    raw_text=comp.text,
                    logprob_stats=lp_stats,
                    ttft_ms=ttft_ms,
                    e2e_latency_ms=e2e_ms,
                    wave_id=wave_id,
                )
                gen_records.append(rec)
                trace_records.append(make_trace_record(qid, s_idx, signals, decimals=3))

        return gen_records, trace_records


def make_runner(
    backend: str,
    run_config: ResolvedRunConfig,
    output_dir: str | Path,
    *,
    resume: bool = True,
    fail_after: Optional[int] = None,
    gpu_memory_utilization: Optional[float] = None,
    enforce_eager: bool = False,
) -> BaseRunner:
    """Factory returning `MockRunner` or lazy-loaded `VLLMRunner`."""
    if backend == "mock":
        return MockRunner(run_config, output_dir, resume=resume, fail_after=fail_after)
    if backend == "vllm":
        return VLLMRunner(
            run_config,
            output_dir,
            resume=resume,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
        )
    raise ValueError(f"Unknown backend {backend!r}; expected 'vllm' or 'mock'")
