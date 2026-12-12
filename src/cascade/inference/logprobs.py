"""Pure-function token confidence signals, window aggregation, and compressed traces."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from ..schemas import LogprobStats


@dataclass(frozen=True)
class TokenSignal:
    """Per-token uncertainty triplet extracted from top-k logprobs."""

    chosen_lp: float
    entropy: float
    margin: float

    def as_rounded_list(self, decimals: int = 3) -> list[float]:
        def _clean(val: float) -> float:
            r = round(float(val), decimals)
            return 0.0 if r == 0.0 else r

        return [_clean(self.chosen_lp), _clean(self.entropy), _clean(self.margin)]


def compute_token_signals(
    step_logprobs: Sequence[Sequence[float]],
    chosen_logprobs: Optional[Sequence[float]] = None,
) -> list[TokenSignal]:
    """Compute per-token `(chosen_lp, entropy, margin)` from top-k logprob arrays.

    Args:
        step_logprobs: Per-step sequences of top-k candidate log-probabilities.
        chosen_logprobs: Optional explicit chosen-token logprob per step. If omitted,
            uses the maximum (top-1) logprob in each step.

    Returns:
        List of `TokenSignal` instances (same length as `step_logprobs`).
    """
    if chosen_logprobs is not None and len(chosen_logprobs) != len(step_logprobs):
        raise ValueError(
            f"chosen_logprobs length ({len(chosen_logprobs)}) must match "
            f"step_logprobs length ({len(step_logprobs)})"
        )

    signals: list[TokenSignal] = []
    for idx, raw_step in enumerate(step_logprobs):
        if not raw_step:
            raise ValueError(f"Step {idx} has an empty top-k logprobs sequence")
        vals = [float(x) for x in raw_step]
        if any(not math.isfinite(x) for x in vals):
            raise ValueError(f"Step {idx} contains non-finite logprob values: {vals!r}")

        sorted_lps = sorted(vals, reverse=True)
        top1 = sorted_lps[0]
        chosen_lp = float(chosen_logprobs[idx]) if chosen_logprobs is not None else top1
        if not math.isfinite(chosen_lp):
            raise ValueError(f"Step {idx} chosen_lp is non-finite: {chosen_lp!r}")

        # Numerically stable top-k renormalized Shannon entropy: H = -sum(p_j * log p_j)
        arr = np.asarray(sorted_lps, dtype=np.float64)
        shifted = arr - arr[0]  # arr[0] == max(arr), so shifted <= 0
        exp_vals = np.exp(shifted)
        sum_exp = float(np.sum(exp_vals))
        log_z = math.log(sum_exp)
        probs = exp_vals / sum_exp
        log_probs = shifted - log_z
        entropy = float(-np.sum(probs * log_probs))
        if entropy < 0.0:
            entropy = 0.0

        margin = max(0.0, float(sorted_lps[0] - sorted_lps[1])) if len(sorted_lps) >= 2 else 0.0
        signals.append(TokenSignal(chosen_lp=chosen_lp, entropy=entropy, margin=margin))

    return signals


def window_stats(lps: np.ndarray, window_size: int) -> tuple[float, float, float]:
    """Return bottom-decile mean, minimum and tail mean for validated logprobs."""
    n_tokens = len(lps)
    if not n_tokens:
        return 0.0, 0.0, 0.0
    w = min(window_size, n_tokens)
    cs = np.concatenate(([0.0], np.cumsum(lps)))
    window_means = (cs[w:] - cs[:-w]) / float(w)
    min_window_conf = float(np.min(window_means))
    k_win = max(1, math.ceil(0.10 * len(window_means)))
    bottom10_window_conf = float(np.mean(np.sort(window_means)[:k_win]))

    tail_len = min(32, n_tokens)
    tail32_mean_logprob = float(np.mean(lps[-tail_len:]))

    return bottom10_window_conf, min_window_conf, tail32_mean_logprob


def summarize_logprobs(
    token_signals: Sequence[TokenSignal],
    *,
    window_size: int = 32,
) -> LogprobStats:
    """Aggregate per-token signals into a validated `LogprobStats` summary.

    Sliding window confidence is computed over all contiguous windows of length
    `w = min(window_size, n_tokens)` on `chosen_lp`:
      - `min_window_conf = min(W)`
      - `bottom10_window_conf = mean(lowest ceil(0.10 * len(W)) window means)`
    """
    if type(window_size) is not int or window_size <= 0:
        raise ValueError(f"window_size must be a positive int, got {window_size!r}")

    n_tokens = len(token_signals)
    if n_tokens == 0:
        return LogprobStats(
            n_tokens=0,
            mean_logprob=0.0,
            sum_logprob=0.0,
            min_logprob=0.0,
            p05_logprob=0.0,
            p10_logprob=0.0,
            bottom10_window_conf=0.0,
            min_window_conf=0.0,
            tail32_mean_logprob=0.0,
            mean_entropy=0.0,
            max_entropy=0.0,
            p90_entropy=0.0,
            mean_margin=0.0,
            p10_margin=0.0,
        )

    lps = np.array([s.chosen_lp for s in token_signals], dtype=np.float64)
    ents = np.array([s.entropy for s in token_signals], dtype=np.float64)
    mgns = np.array([s.margin for s in token_signals], dtype=np.float64)

    bottom10_window_conf, min_window_conf, tail32_mean_logprob = window_stats(lps, window_size)

    return LogprobStats(
        n_tokens=n_tokens,
        mean_logprob=float(np.mean(lps)),
        sum_logprob=float(np.sum(lps)),
        min_logprob=float(np.min(lps)),
        p05_logprob=float(np.percentile(lps, 5)),
        p10_logprob=float(np.percentile(lps, 10)),
        bottom10_window_conf=bottom10_window_conf,
        min_window_conf=min_window_conf,
        tail32_mean_logprob=tail32_mean_logprob,
        mean_entropy=max(0.0, float(np.mean(ents))),
        max_entropy=max(0.0, float(np.max(ents))),
        p90_entropy=max(0.0, float(np.percentile(ents, 90))),
        mean_margin=max(0.0, float(np.mean(mgns))),
        p10_margin=max(0.0, float(np.percentile(mgns, 10))),
    )


def make_trace_record(
    question_id: str,
    sample_idx: int,
    token_signals: Sequence[TokenSignal],
    *,
    decimals: int = 3,
) -> dict[str, Any]:
    """Build a compact JSON-serializable per-token trace record."""
    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError(f"question_id must be a non-empty string, got {question_id!r}")
    if type(sample_idx) is not int or sample_idx < 0:
        raise ValueError(f"sample_idx must be an int >= 0, got {sample_idx!r}")
    return {
        "question_id": question_id,
        "sample_idx": sample_idx,
        "tokens": [sig.as_rounded_list(decimals=decimals) for sig in token_signals],
    }


def _validate_and_round_trace(record: Any, decimals: int = 3) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"Trace record must be a dict, got {type(record).__name__}")
    qid = record.get("question_id")
    sidx = record.get("sample_idx")
    tokens = record.get("tokens")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError(f"Invalid trace question_id: {qid!r}")
    if type(sidx) is not int or sidx < 0:
        raise ValueError(f"Invalid trace sample_idx: {sidx!r}")
    if not isinstance(tokens, list):
        raise ValueError(f"Trace tokens must be a list, got {type(tokens).__name__}")

    cleaned_tokens: list[list[float]] = []
    for t_idx, triple in enumerate(tokens):
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            raise ValueError(f"Trace token {t_idx} must be a 3-element list, got {triple!r}")
        row: list[float] = []
        for val in triple:
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f"Trace token {t_idx} contains non-finite value: {val!r}")
            r = round(float(val), decimals)
            row.append(0.0 if r == 0.0 else r)
        cleaned_tokens.append(row)
    return {"question_id": qid, "sample_idx": sidx, "tokens": cleaned_tokens}


def append_traces_gz(
    path: str | Path,
    records: Iterable[dict[str, Any]],
    *,
    decimals: int = 3,
) -> Path:
    """Append compact rounded token traces to a `.traces.jsonl.gz` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_lines: list[str] = []
    for rec in records:
        cleaned = _validate_and_round_trace(rec, decimals=decimals)
        payload_lines.append(json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    if not payload_lines:
        return out_path
    with gzip.open(out_path, "at", encoding="utf-8") as handle:
        handle.write("\n".join(payload_lines) + "\n")
    return out_path


def read_traces_gz(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate compressed traces, deduplicating by `(question_id, sample_idx)`.

    Later complete records overwrite earlier entries for the same `(question_id, sample_idx)`
    while preserving deterministic first-seen key ordering.
    """
    in_path = Path(path)
    if not in_path.exists():
        return []
    deduped: dict[tuple[str, int], dict[str, Any]] = {}
    with gzip.open(in_path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{in_path}:{line_no}: invalid JSON in trace: {exc}") from exc
            cleaned = _validate_and_round_trace(raw, decimals=6)
            key = (cleaned["question_id"], cleaned["sample_idx"])
            deduped[key] = cleaned
    return list(deduped.values())
