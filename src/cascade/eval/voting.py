"""Invariant-preserving majority voting and equivalence clustering.

Design guarantees:
  1. Per-sample correctness is never OR-aggregated across samples.
  2. For any pool and any size-1 subset, `majority_vote@1 == oracle_pass@1`
     holds identically.
  3. For any pool and any subset size n >= 1, `majority_vote@n <= oracle_pass@n`
     holds identically.
  4. Mathematically equivalent non-numeric / unordered answers (e.g.,
     `\\frac{1}{2}x` vs `\\frac{x}{2}`, `1, 2` vs `2, 1`, `-0.0` vs `0.0`) are
     clustered into the same voting bucket via cached `is_equiv` merging.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .grader import canonical_key, is_equiv


@dataclass(frozen=True)
class SamplePool:
    """Per-problem voting pool keeping per-sample correctness strictly separate from clusters."""

    cluster_ids: np.ndarray       # shape (M,), int; -1 means invalid/truncated (does not vote)
    sample_correct: np.ndarray    # shape (M,), bool; independent per-sample strict_correct
    cluster_reps: tuple[str, ...] # deterministic representative prediction for each cluster id


def cluster_predictions(
    preds: Sequence[Optional[str]],
    valid_mask: Sequence[bool],
    *,
    use_math_verify: bool = True,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Cluster valid predictions into mathematical equivalence classes.

    First groups by fast `canonical_key`, then merges unique key buckets whose
    representative predictions satisfy `is_equiv(..., use_math_verify=...)`.
    """
    if len(preds) != len(valid_mask):
        raise ValueError("preds and valid_mask must have the same length")

    # Fast pre-grouping by canonical_key
    key_to_rep: dict[str, str] = {}
    sample_keys: list[Optional[str]] = []
    for pred, is_valid in zip(preds, valid_mask):
        if not is_valid:
            sample_keys.append(None)
            continue
        key = canonical_key(pred)
        sample_keys.append(key)
        if key is not None and key not in key_to_rep:
            key_to_rep[key] = str(pred)

    # Deterministic pairwise equivalence merge across unique keys
    cluster_reps: list[str] = []
    key_to_cluster: dict[str, int] = {}
    equiv_cache: dict[tuple[str, str], bool] = {}

    def _cached_equiv(a: str, b: str) -> bool:
        pair = (a, b) if a <= b else (b, a)
        if pair not in equiv_cache:
            equiv_cache[pair] = is_equiv(a, b, use_math_verify=use_math_verify)[0]
        return equiv_cache[pair]

    for key, rep in key_to_rep.items():
        assigned: Optional[int] = None
        for cid, existing_rep in enumerate(cluster_reps):
            if _cached_equiv(rep, existing_rep):
                assigned = cid
                break
        if assigned is None:
            assigned = len(cluster_reps)
            cluster_reps.append(rep)
        key_to_cluster[key] = assigned

    cluster_ids = np.array(
        [-1 if key is None else key_to_cluster[key] for key in sample_keys],
        dtype=int,
    )
    return cluster_ids, tuple(cluster_reps)


def build_sample_pools(
    rows: Iterable[dict[str, Any]],
    *,
    use_math_verify: bool = True,
) -> dict[tuple[str, str], SamplePool]:
    """Build `(model, question_id) -> SamplePool` without cross-sample OR contamination.

    Accepts dicts containing `question_id` (or legacy `problem_id`), `model`,
    `sample_idx`, `pred`, `strict_correct` (or `correct`), and `is_truncated`
    (or `finish_reason`).
    """
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        qid = row.get("question_id") or row["problem_id"]
        model = str(row.get("model", "default"))
        grouped[(model, str(qid))].append(row)

    pools: dict[tuple[str, str], SamplePool] = {}
    for key, samples in grouped.items():
        ordered = sorted(samples, key=lambda r: int(r["sample_idx"]))
        preds: list[Optional[str]] = []
        valid_mask: list[bool] = []
        correctness: list[bool] = []
        for r in ordered:
            is_trunc = bool(r["is_truncated"]) if "is_truncated" in r else (r.get("finish_reason") == "length")
            pred = r.get("pred")
            raw_ok = r["strict_correct"] if "strict_correct" in r else r["correct"]
            strict_ok = False if is_trunc else bool(raw_ok)
            preds.append(pred)
            valid_mask.append((not is_trunc) and pred is not None and bool(str(pred).strip()))
            correctness.append(strict_ok)

        cluster_ids, reps = cluster_predictions(preds, valid_mask, use_math_verify=use_math_verify)
        pools[key] = SamplePool(
            cluster_ids=cluster_ids,
            sample_correct=np.array(correctness, dtype=bool),
            cluster_reps=reps,
        )
    return pools


def subset_vote_correctness(pool: SamplePool, subset_indices: np.ndarray) -> float:
    """Expected correctness of majority vote on `subset_indices` under uniform tie-breaking.

    Winning cluster correctness is evaluated strictly from the samples belonging
    to that cluster inside `subset_indices`, guaranteeing:
      - At n=1: equals `sample_correct[i]` identically (zero OR leakage).
      - At any n: never exceeds `subset_oracle_pass(pool, subset_indices)`.
    """
    sub_clusters = pool.cluster_ids[subset_indices]
    sub_correct = pool.sample_correct[subset_indices]
    valid_mask = sub_clusters >= 0
    if not np.any(valid_mask):
        return 0.0

    valid_clusters = sub_clusters[valid_mask]
    valid_correct = sub_correct[valid_mask]
    unique_c, counts = np.unique(valid_clusters, return_counts=True)
    max_count = counts.max()
    winners = unique_c[counts == max_count]

    winner_scores = [float(valid_correct[valid_clusters == cid].mean()) for cid in winners]
    return float(np.mean(winner_scores))


def subset_oracle_pass(pool: SamplePool, subset_indices: np.ndarray) -> float:
    """1.0 if at least one sample in `subset_indices` is strictly correct, else 0.0."""
    return 1.0 if bool(pool.sample_correct[subset_indices].any()) else 0.0


def paired_vote_and_oracle(
    pool: SamplePool,
    n: int,
    rng: np.random.Generator,
    n_subsets: int = 200,
) -> tuple[float, float]:
    """Evaluate `(majority_vote@n, oracle_pass@n)` on the exact same size-`n` subsets."""
    m = len(pool.cluster_ids)
    if n <= 0 or n > m:
        raise ValueError(f"Requested n={n} samples, but pool has m={m}")

    if n == m:
        subsets = [np.arange(m, dtype=int)]
    elif n == 1:
        # Exact expectation over all M singletons eliminates Monte Carlo noise at n=1.
        subsets = [np.array([i], dtype=int) for i in range(m)]
    else:
        subsets = [rng.choice(m, size=n, replace=False) for _ in range(n_subsets)]

    vote_total = 0.0
    oracle_total = 0.0
    for idx in subsets:
        vote_total += subset_vote_correctness(pool, idx)
        oracle_total += subset_oracle_pass(pool, idx)
    k = len(subsets)
    return vote_total / k, oracle_total / k


def expected_vote_accuracy(
    pool: SamplePool,
    n: int,
    rng: np.random.Generator,
    n_subsets: int = 200,
) -> float:
    """Expected majority-vote accuracy at sample size `n`."""
    vote_acc, _ = paired_vote_and_oracle(pool, n, rng, n_subsets=n_subsets)
    return vote_acc


def vote_matrix(
    pools: dict[tuple[str, str], SamplePool],
    model: str,
    question_ids: Sequence[str],
    grid: Sequence[int],
    *,
    seed: int = 0,
    n_subsets: int = 200,
) -> np.ndarray:
    """Return `[len(question_ids), len(grid)]` matrix of expected majority-vote accuracies."""
    rng = np.random.default_rng(seed)
    out = np.full((len(question_ids), len(grid)), np.nan, dtype=float)
    for i, qid in enumerate(question_ids):
        pool = pools.get((model, qid))
        if pool is None:
            continue
        m = len(pool.cluster_ids)
        for j, n in enumerate(grid):
            if n <= m:
                out[i, j] = expected_vote_accuracy(pool, n, rng, n_subsets=n_subsets)
    return out
