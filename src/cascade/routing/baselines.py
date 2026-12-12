"""Static upper concave frontier (B0), consistency cascade (B1), and hindsight Oracle bounds."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class StaticPolicyPoint:
    """One fixed (input-independent) inference policy evaluated on an aligned question cohort."""

    name: str
    per_q_cost: np.ndarray  # normalized cost per question (shape N)
    per_q_acc: np.ndarray   # expected correctness per question in [0, 1] (shape N)

    def __post_init__(self) -> None:
        if len(self.per_q_cost) == 0 or len(self.per_q_cost) != len(self.per_q_acc):
            raise ValueError(f"{self.name}: per_q_cost and per_q_acc must be non-empty and aligned")

    @property
    def mean_cost(self) -> float:
        return float(np.mean(self.per_q_cost))

    @property
    def mean_acc(self) -> float:
        return float(np.mean(self.per_q_acc))


class StaticFrontier:
    """Upper concave hull of nondominated static inference policies (B0)."""

    def __init__(self, points: Sequence[StaticPolicyPoint]) -> None:
        if not points:
            raise ValueError("StaticFrontier requires at least one StaticPolicyPoint")
        self.all_points = list(points)
        self.vertices = self._build_upper_concave_hull(points)

    @classmethod
    def from_scalars(cls, points: Sequence[tuple[float, float, str]]) -> StaticFrontier:
        """Build a frontier from scalar `(cost, accuracy, name)` tuples (unit tests/analysis)."""
        wrapped = [
            StaticPolicyPoint(
                name=name,
                per_q_cost=np.array([float(cost)], dtype=np.float64),
                per_q_acc=np.array([float(acc)], dtype=np.float64),
            )
            for cost, acc, name in points
        ]
        return cls(wrapped)

    @staticmethod
    def _build_upper_concave_hull(points: Sequence[StaticPolicyPoint]) -> list[StaticPolicyPoint]:
        ordered = sorted(points, key=lambda p: (p.mean_cost, -p.mean_acc, p.name))
        # Deduplicate identical costs (keep highest accuracy) and drop dominated points
        nondominated: list[StaticPolicyPoint] = []
        for pt in ordered:
            if nondominated:
                prev = nondominated[-1]
                if np.isclose(pt.mean_cost, prev.mean_cost, rtol=1e-12, atol=1e-15):
                    continue
                if pt.mean_acc <= prev.mean_acc + 1e-15:
                    continue
            nondominated.append(pt)

        hull: list[StaticPolicyPoint] = []
        for pt in nondominated:
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                lhs = (b.mean_acc - a.mean_acc) * (pt.mean_cost - b.mean_cost)
                rhs = (pt.mean_acc - b.mean_acc) * (b.mean_cost - a.mean_cost)
                if lhs > rhs + 1e-15:
                    break
                hull.pop()
            hull.append(pt)
        return hull

    @property
    def min_cost(self) -> float:
        return self.vertices[0].mean_cost

    @property
    def max_cost(self) -> float:
        return self.vertices[-1].mean_cost

    def mixture_at(self, cost: float) -> tuple[StaticPolicyPoint, StaticPolicyPoint, float]:
        """Return `(left_vertex, right_vertex, weight_right)` interpolating the frontier at `cost`."""
        hull = self.vertices
        if cost <= hull[0].mean_cost or len(hull) == 1:
            return hull[0], hull[0], 0.0
        if cost >= hull[-1].mean_cost:
            return hull[-1], hull[-1], 0.0
        for left, right in zip(hull, hull[1:]):
            if left.mean_cost <= cost <= right.mean_cost:
                denom = right.mean_cost - left.mean_cost
                weight = 0.0 if denom <= 0 else float(np.clip((cost - left.mean_cost) / denom, 0.0, 1.0))
                return left, right, weight
        return hull[-1], hull[-1], 0.0

    def accuracy_at(self, cost: float) -> float:
        """Interpolated static frontier mean accuracy at `cost`."""
        left, right, w = self.mixture_at(cost)
        return float((1.0 - w) * left.mean_acc + w * right.mean_acc)

    def per_question_accuracy_at(self, cost: float) -> np.ndarray:
        """Paired per-question expected accuracy of the static mixture at `cost`."""
        left, right, w = self.mixture_at(cost)
        return (1.0 - w) * left.per_q_acc + w * right.per_q_acc


@dataclass(frozen=True)
class CascadeDecisionResult:
    """Per-question routing outcome shared by baselines, policies, and oracles."""

    method: str
    target_budget_x: float
    feasible: bool
    escalation_prob: np.ndarray   # shape (N,), stage-to-7B escalation prob (or stage1+stage2 indicator)
    per_q_acc: np.ndarray         # shape (N,)
    per_q_cost: np.ndarray        # shape (N,) in raw axis units
    stage_details: dict[str, object]


class ConsistencyCascadeBaseline:
    """Agreement-based cascade baseline (B1): k-sample majority vote -> 7B greedy."""

    def __init__(self, first_stage_model: str, k: int = 4) -> None:
        self.first_stage_model = first_stage_model
        self.k = int(k)
        self._mixture_by_budget: dict[float, Optional[tuple[int, int, float]]] = {}

    @staticmethod
    def _candidate_thresholds(
        max_votes: np.ndarray,
        first_acc: np.ndarray,
        first_cost_x: np.ndarray,
        large_acc: np.ndarray,
        large_cost_x: np.ndarray,
        k: int,
    ) -> list[StaticPolicyPoint]:
        candidates: list[StaticPolicyPoint] = []
        for t in range(k + 2):
            esc = (max_votes < t).astype(np.float64)
            cost = first_cost_x + esc * large_cost_x
            acc = first_acc + esc * (large_acc - first_acc)
            candidates.append(StaticPolicyPoint(name=f"t={t}", per_q_cost=cost, per_q_acc=acc))
        return candidates

    def _fit_mixture(
        self,
        max_votes: np.ndarray,
        first_acc: np.ndarray,
        first_cost_x: np.ndarray,
        large_acc: np.ndarray,
        large_cost_x: np.ndarray,
        target_budget_x: float,
    ) -> Optional[tuple[int, int, float]]:
        candidates = self._candidate_thresholds(
            max_votes, first_acc, first_cost_x, large_acc, large_cost_x, self.k
        )
        if candidates[0].mean_cost > target_budget_x + 1e-12:
            return None
        frontier = StaticFrontier(candidates)
        left, right, w = frontier.mixture_at(target_budget_x)
        return int(left.name.split("=")[1]), int(right.name.split("=")[1]), float(w)

    def evaluate_oof_2fold(
        self,
        *,
        max_votes: np.ndarray,
        first_acc: np.ndarray,
        first_cost_raw: np.ndarray,
        large_acc: np.ndarray,
        large_cost_raw: np.ndarray,
        difficulties: Sequence[Optional[int]],
        target_budget_x: float,
        seed: int = 42,
        unit_cost_raw: Optional[np.ndarray] = None,
    ) -> CascadeDecisionResult:
        """Evaluate B1 with stratified 2-fold out-of-fold threshold calibration."""
        n = len(max_votes)
        unit_arr = large_cost_raw if unit_cost_raw is None else np.asarray(unit_cost_raw, dtype=np.float64)
        grouped: dict[Optional[int], list[int]] = defaultdict(list)
        for idx, lv in enumerate(difficulties):
            grouped[lv].append(idx)
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(g) for g in grouped.values()])
        folds = (order[::2], order[1::2])

        esc_prob = np.zeros(n, dtype=np.float64)
        fold_mixtures: list[tuple[int, int, float]] = []
        for train_idx, test_idx in (folds, folds[::-1]):
            train_unit = float(np.mean(unit_arr[train_idx]))
            mix = self._fit_mixture(
                max_votes[train_idx],
                first_acc[train_idx],
                first_cost_raw[train_idx] / train_unit,
                large_acc[train_idx],
                large_cost_raw[train_idx] / train_unit,
                target_budget_x,
            )
            if mix is None:
                return CascadeDecisionResult(
                    method=f"B1_{self.first_stage_model.lower()}_sample{self.k}",
                    target_budget_x=target_budget_x,
                    feasible=False,
                    escalation_prob=np.zeros(n, dtype=np.float64),
                    per_q_acc=first_acc.copy(),
                    per_q_cost=first_cost_raw.copy(),
                    stage_details={"reason": "first_stage_exceeds_budget"},
                )
            t1, t2, w = mix
            sw1 = (max_votes[test_idx] < t1).astype(np.float64)
            sw2 = (max_votes[test_idx] < t2).astype(np.float64)
            esc_prob[test_idx] = (1.0 - w) * sw1 + w * sw2
            fold_mixtures.append(mix)

        per_q_acc = first_acc + esc_prob * (large_acc - first_acc)
        per_q_cost = first_cost_raw + esc_prob * large_cost_raw
        return CascadeDecisionResult(
            method=f"B1_{self.first_stage_model.lower()}_sample{self.k}",
            target_budget_x=target_budget_x,
            feasible=True,
            escalation_prob=esc_prob,
            per_q_acc=per_q_acc,
            per_q_cost=per_q_cost,
            stage_details={"fold_mixtures": fold_mixtures},
        )


class OracleCascade:
    """Hindsight optimal routing upper bounds via exact fractional / LP relaxation."""

    @staticmethod
    def solve_2tier(
        *,
        y_small: np.ndarray,
        y_large: np.ndarray,
        c_small_raw: np.ndarray,
        c_large_raw: np.ndarray,
        target_budget_x: float,
        cost_unit: Optional[float] = None,
    ) -> CascadeDecisionResult:
        """Exact fractional 0-1 knapsack upper bound for `small -> large` at `target_budget_x`."""
        y_s = np.asarray(y_small, dtype=np.float64)
        y_l = np.asarray(y_large, dtype=np.float64)
        c_s = np.asarray(c_small_raw, dtype=np.float64)
        c_l = np.asarray(c_large_raw, dtype=np.float64)
        n = len(y_s)
        unit = float(np.mean(c_l)) if cost_unit is None else float(cost_unit)
        if unit <= 0.0:
            raise ValueError("Mean 7B cost must be strictly positive")

        room = target_budget_x * unit * n - float(np.sum(c_s))
        if room < -1e-9:
            return CascadeDecisionResult(
                method="Oracle_2tier",
                target_budget_x=target_budget_x,
                feasible=False,
                escalation_prob=np.zeros(n, dtype=np.float64),
                per_q_acc=y_s.copy(),
                per_q_cost=c_s.copy(),
                stage_details={"reason": "first_stage_exceeds_budget"},
            )

        room = max(0.0, room)
        gain = y_l - y_s
        profitable = np.flatnonzero(gain > 0.0)
        # Sort by descending gain-per-unit-cost (efficiency)
        eff = np.where(c_l[profitable] > 0.0, gain[profitable] / c_l[profitable], np.inf)
        order = profitable[np.argsort(-eff, kind="mergesort")]

        esc = np.zeros(n, dtype=np.float64)
        rem = room
        for idx in order:
            if rem <= 1e-12:
                break
            cost_i = float(c_l[idx])
            if cost_i <= 0.0:
                esc[idx] = 1.0
            elif cost_i <= rem:
                esc[idx] = 1.0
                rem -= cost_i
            else:
                esc[idx] = rem / cost_i
                rem = 0.0

        per_q_acc = y_s + esc * (y_l - y_s)
        per_q_cost = c_s + esc * c_l
        return CascadeDecisionResult(
            method="Oracle_2tier",
            target_budget_x=target_budget_x,
            feasible=True,
            escalation_prob=esc,
            per_q_acc=per_q_acc,
            per_q_cost=per_q_cost,
            stage_details={"oracle_type": "2tier_fractional_knapsack"},
        )

    @staticmethod
    def solve_3tier(
        *,
        y_05: np.ndarray,
        y_15: np.ndarray,
        y_7b: np.ndarray,
        c_05_raw: np.ndarray,
        c_15_raw: np.ndarray,
        c_7b_raw: np.ndarray,
        target_budget_x: float,
        cost_unit: Optional[float] = None,
    ) -> CascadeDecisionResult:
        """Exact LP relaxation upper bound for sequential 3-tier `0.5B -> 1.5B -> 7B`."""
        y0 = np.asarray(y_05, dtype=np.float64)
        y1 = np.asarray(y_15, dtype=np.float64)
        y2 = np.asarray(y_7b, dtype=np.float64)
        c0 = np.asarray(c_05_raw, dtype=np.float64)
        c1 = np.asarray(c_15_raw, dtype=np.float64)
        c2 = np.asarray(c_7b_raw, dtype=np.float64)
        n = len(y0)
        unit = float(np.mean(c2)) if cost_unit is None else float(cost_unit)
        if unit <= 0.0:
            raise ValueError("Mean 7B cost must be strictly positive")

        room = target_budget_x * unit * n - float(np.sum(c0))
        if room < -1e-9:
            return CascadeDecisionResult(
                method="Oracle_3tier",
                target_budget_x=target_budget_x,
                feasible=False,
                escalation_prob=np.zeros(n, dtype=np.float64),
                per_q_acc=y0.copy(),
                per_q_cost=c0.copy(),
                stage_details={"reason": "first_stage_exceeds_budget"},
            )

        room = max(0.0, room)
        # Decision variables x = [p_stop_at_15 (0..n-1), p_reach_7b (n..2n-1)]
        # Maximize sum_i [ p1_i * (y1_i - y0_i) + p2_i * (y2_i - y0_i) ]
        # Subject to:
        #   p1_i + p2_i <= 1  for each i
        #   sum_i [ p1_i * c1_i + p2_i * (c1_i + c2_i) ] <= room
        #   0 <= p1_i, p2_i <= 1
        obj = -np.concatenate([y1 - y0, y2 - y0])
        # Build sparse inequality matrix with scipy.sparse for fast HiGHS solve
        from scipy.sparse import csc_matrix

        rows_idx: list[int] = []
        cols_idx: list[int] = []
        vals: list[float] = []
        # Per-question simplex constraints (rows 0..n-1)
        for i in range(n):
            rows_idx.extend([i, i])
            cols_idx.extend([i, n + i])
            vals.extend([1.0, 1.0])
        # Budget constraint (row n)
        for i in range(n):
            rows_idx.extend([n, n])
            cols_idx.extend([i, n + i])
            vals.extend([float(c1[i]), float(c1[i] + c2[i])])

        a_ub = csc_matrix((vals, (rows_idx, cols_idx)), shape=(n + 1, 2 * n))
        b_ub = np.concatenate([np.ones(n, dtype=np.float64), np.array([room], dtype=np.float64)])
        res = linprog(c=obj, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
        if not res.success:
            raise RuntimeError(f"3-tier Oracle LP failed: {res.message}")

        p1 = np.clip(res.x[:n], 0.0, 1.0)
        p2 = np.clip(res.x[n:], 0.0, 1.0)
        p0 = np.clip(1.0 - p1 - p2, 0.0, 1.0)
        per_q_acc = p0 * y0 + p1 * y1 + p2 * y2
        per_q_cost = c0 + (p1 + p2) * c1 + p2 * c2
        return CascadeDecisionResult(
            method="Oracle_3tier",
            target_budget_x=target_budget_x,
            feasible=True,
            escalation_prob=p2,
            per_q_acc=per_q_acc,
            per_q_cost=per_q_cost,
            stage_details={
                "oracle_type": "3tier_lp_relaxation",
                "stage1_escalation_rate": float(np.mean(p1 + p2)),
                "stage2_escalation_rate": float(np.mean(p2)),
            },
        )
