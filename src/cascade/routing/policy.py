"""Zero-leakage single-pass routing policies (A1-A5) with frozen out-of-sample calibration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..schemas import GenerationRecord, GradeRecord
from .baselines import CascadeDecisionResult
from .features import build_feature_matrix


@dataclass(frozen=True)
class ModelSplitData:
    """Aligned per-question records and raw costs for one model on one split."""

    model_key: str
    generations: list[GenerationRecord]
    grades: list[GradeRecord]
    strict_correct: np.ndarray        # shape (N,), float64 in {0.0, 1.0}
    costs: dict[str, np.ndarray]      # axis -> raw per-question cost (shape N)
    window_overrides: Optional[dict[tuple[str, int], dict[str, float]]] = None


@dataclass(frozen=True)
class SplitBundle:
    """Aligned multi-model dataset bundle for zero-leakage fitting or evaluation."""

    dataset: str
    split: str
    question_ids: list[str]
    difficulties: list[Optional[int]]
    models: dict[str, ModelSplitData]

    def reference_cost_axis(self, axis: str) -> str:
        """Return the fair single-model reference axis for `1.0x` normalization and `B0` frontier.

        Static single-model serving never requires VRAM co-location, so `measured_usd_colocated`
        normalizes `1.0x` and builds `B0` against exclusive `measured_usd_two_stage` USD whenever
        available (preventing degraded co-located 7B from artificially inflating cascade gains).
        """
        if (
            axis == "measured_usd_colocated"
            and "7B" in self.models
            and "measured_usd_two_stage" in self.models["7B"].costs
        ):
            return "measured_usd_two_stage"
        return axis

    def cost_unit(self, axis: str) -> float:
        """Mean exclusive 7B greedy cost on this split (defines `1.0x` on `axis`)."""
        ref_axis = self.reference_cost_axis(axis)
        if "7B" not in self.models or ref_axis not in self.models["7B"].costs:
            raise ValueError(f"SplitBundle missing 7B costs for axis {ref_axis!r}")
        unit = float(np.mean(self.models["7B"].costs[ref_axis]))
        if unit <= 0.0:
            raise ValueError(f"Non-positive 7B cost unit on axis {ref_axis!r}: {unit}")
        return unit

    def feature_matrix(self, model_key: str, feature_set: str) -> np.ndarray:
        md = self.models[model_key]
        return build_feature_matrix(
            md.generations,
            md.grades,
            feature_set=feature_set,
            window_overrides=md.window_overrides,
        )


def _fit_binary_classifier(
    x: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = 42,
    cv_folds: int = 5,
) -> Any:
    """Fit an L2-regularized LogisticRegressionCV pipeline (with single-class fallback)."""
    y_int = np.asarray(y, dtype=int)
    classes, counts = np.unique(y_int, return_counts=True)
    if len(classes) < 2:
        clf = DummyClassifier(strategy="prior")
        clf.fit(x, y_int)
        return clf

    min_count = int(np.min(counts))
    eff_cv = min(cv_folds, min_count)
    if eff_cv >= 2:
        estimator = LogisticRegressionCV(
            cv=eff_cv,
            scoring="neg_log_loss",
            max_iter=1000,
            random_state=seed,
        )
    else:
        estimator = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
    pipe.fit(x, y_int)
    return pipe


def _predict_positive_prob(model: Any, x: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(x)
    classes = list(model.classes_)
    if 1 in classes:
        return np.asarray(probs[:, classes.index(1)], dtype=np.float64)
    return np.zeros(len(x), dtype=np.float64)


def _fit_log_cost_regressor(
    x: np.ndarray,
    raw_costs: np.ndarray,
    *,
    cv_folds: int = 5,
    alphas: Optional[np.ndarray] = None,
    cost_floor_ratio: float = 0.05,
) -> tuple[Pipeline, float]:
    """Fit RidgeCV on `log1p(raw_cost)` and return `(pipeline, positive_floor)`."""
    if alphas is None:
        alphas = np.logspace(-2, 4, 25)
    y_log = np.log1p(np.maximum(np.asarray(raw_costs, dtype=np.float64), 0.0))
    eff_cv = min(cv_folds, len(y_log))
    ridge = RidgeCV(alphas=alphas, cv=eff_cv if eff_cv >= 2 else None)
    pipe = Pipeline([("scaler", StandardScaler()), ("reg", ridge)])
    pipe.fit(x, y_log)
    mean_cost = float(np.mean(raw_costs))
    floor = max(1e-12, cost_floor_ratio * mean_cost)
    return pipe, floor


def _predict_cost(pipe: Pipeline, floor: float, x: np.ndarray) -> np.ndarray:
    pred_log = np.asarray(pipe.predict(x), dtype=np.float64)
    # Clamp upper exponent defensively against extreme OOD feature outliers
    pred_log = np.clip(pred_log, -20.0, 60.0)
    return np.maximum(np.expm1(pred_log), floor)


def _calibrate_2tier_threshold(
    train_scores: np.ndarray,
    c_small_x: np.ndarray,
    c_large_x: np.ndarray,
    target_budget_x: float,
) -> tuple[bool, float]:
    """Select frozen escalation threshold `tau` on `train_cal` so train cost <= target_budget_x."""
    n = len(train_scores)
    base_cost = float(np.mean(c_small_x))
    if base_cost > target_budget_x + 1e-12:
        return False, float("inf")

    # Sort descending by escalation priority score (deterministic mergesort tie-break)
    order = np.argsort(-train_scores, kind="mergesort")
    cum_added = np.cumsum(c_large_x[order]) / float(n)
    total_costs = base_cost + cum_added
    feasible_counts = np.flatnonzero(total_costs <= target_budget_x + 1e-12)
    if len(feasible_counts) == 0:
        return True, float("inf")

    m = int(feasible_counts[-1]) + 1
    if m >= n:
        return True, float("-inf")
    tau = 0.5 * float(train_scores[order[m - 1]] + train_scores[order[m]])
    return True, tau


def _serialize_threshold(tau: float) -> float | str:
    """Convert threshold to RFC-8259 JSON-compliant value (`+inf`/`-inf` for unbounded sentinels)."""
    if math.isnan(tau):
        raise ValueError("Routing threshold must not be NaN")
    if math.isfinite(tau):
        return float(tau)
    return "+inf" if tau > 0.0 else "-inf"


def _extract_model_weights(model: Any) -> dict[str, Any]:
    """Extract serializable deterministic model parameters for provenance & zero-leakage tests."""
    if isinstance(model, DummyClassifier):
        return {"kind": "dummy", "class_prior": model.class_prior_.tolist()}
    if isinstance(model, Pipeline):
        step = model.steps[-1][1]
        out: dict[str, Any] = {"kind": type(step).__name__}
        if hasattr(step, "coef_"):
            out["coef"] = np.asarray(step.coef_).tolist()
        if hasattr(step, "intercept_"):
            out["intercept"] = np.asarray(step.intercept_).tolist()
        if hasattr(step, "alpha_"):
            out["alpha"] = float(step.alpha_)
        return out
    return {"kind": type(model).__name__}


class BaseRoutingPolicy(ABC):
    """Common interface for zero-leakage calibrated single-pass cascade policies."""

    name: str
    feature_set: str

    def __init__(self, *, seed: int = 42, cv_folds: int = 5) -> None:
        self.seed = int(seed)
        self.cv_folds = int(cv_folds)
        self._thresholds: dict[float, tuple[bool, Any]] = {}
        self._fitted_axis: Optional[str] = None

    @abstractmethod
    def _fit_scorers(self, train_bundle: SplitBundle, axis: str) -> None:
        """Fit internal scoring models strictly on `train_bundle`."""

    @abstractmethod
    def score(self, bundle: SplitBundle) -> Any:
        """Compute read-only priority score(s) for `bundle` without modifying fitted state."""

    @abstractmethod
    def fit(
        self,
        train_bundle: SplitBundle,
        budgets: Sequence[float],
        axis: str,
    ) -> BaseRoutingPolicy:
        """Fit scorer(s) and freeze budget threshold(s) strictly on `train_bundle`."""

    @abstractmethod
    def route(
        self,
        eval_bundle: SplitBundle,
        budget: float,
        axis: str,
    ) -> CascadeDecisionResult:
        """Apply frozen policy and threshold to `eval_bundle` (strictly read-only)."""

    @abstractmethod
    def get_frozen_state(self) -> dict[str, Any]:
        """Return exact fitted weights and frozen thresholds."""


class _Base2TierPolicy(BaseRoutingPolicy):
    """Shared 2-tier (`1.5B -> 7B`) fit/route machinery for A1, A2, A3, A4."""

    small_model: str = "1.5B"
    large_model: str = "7B"

    def fit(
        self,
        train_bundle: SplitBundle,
        budgets: Sequence[float],
        axis: str,
    ) -> _Base2TierPolicy:
        self._fitted_axis = axis
        self._fit_scorers(train_bundle, axis)
        train_scores = self.score(train_bundle)
        unit = train_bundle.cost_unit(axis)
        c_small_x = train_bundle.models[self.small_model].costs[axis] / unit
        c_large_x = train_bundle.models[self.large_model].costs[axis] / unit

        self._thresholds = {}
        for budget in budgets:
            b = float(budget)
            self._thresholds[b] = _calibrate_2tier_threshold(train_scores, c_small_x, c_large_x, b)
        return self

    def route(
        self,
        eval_bundle: SplitBundle,
        budget: float,
        axis: str,
    ) -> CascadeDecisionResult:
        b = float(budget)
        if self._fitted_axis != axis or b not in self._thresholds:
            raise ValueError(
                f"{self.name} was not fitted for axis={axis!r}, budget={b}; call fit() first."
            )
        feasible, tau = self._thresholds[b]
        y_small = eval_bundle.models[self.small_model].strict_correct
        y_large = eval_bundle.models[self.large_model].strict_correct
        c_small = eval_bundle.models[self.small_model].costs[axis]
        c_large = eval_bundle.models[self.large_model].costs[axis]

        if not feasible:
            return CascadeDecisionResult(
                method=self.name,
                target_budget_x=b,
                feasible=False,
                escalation_prob=np.zeros(len(y_small), dtype=np.float64),
                per_q_acc=y_small.copy(),
                per_q_cost=c_small.copy(),
                stage_details={
                    "threshold": _serialize_threshold(tau),
                    "first_stage_model": self.small_model,
                    "reason": "first_stage_exceeds_budget",
                },
            )

        eval_scores = self.score(eval_bundle)
        esc = (eval_scores > tau).astype(np.float64)
        per_q_acc = y_small + esc * (y_large - y_small)
        per_q_cost = c_small + esc * c_large
        return CascadeDecisionResult(
            method=self.name,
            target_budget_x=b,
            feasible=True,
            escalation_prob=esc,
            per_q_acc=per_q_acc,
            per_q_cost=per_q_cost,
            stage_details={
                "threshold": _serialize_threshold(tau),
                "first_stage_model": self.small_model,
            },
        )


class NaiveNLLPolicy(_Base2TierPolicy):
    """A1: Escalate lowest `mean_logprob` (no learned feature weights; threshold frozen on train)."""

    name = "A1_naive_nll"
    feature_set = "naive"

    def _fit_scorers(self, train_bundle: SplitBundle, axis: str) -> None:
        # No learned weights; score is simply -mean_logprob.
        return None

    def score(self, bundle: SplitBundle) -> np.ndarray:
        x = bundle.feature_matrix(self.small_model, self.feature_set)
        return -x[:, 0]

    def get_frozen_state(self) -> dict[str, Any]:
        return {"name": self.name, "axis": self._fitted_axis, "thresholds": dict(self._thresholds)}


class LocalUncertaintyPolicy(_Base2TierPolicy):
    """A2: Escalate highest predicted small-model error probability P(y_1.5B = 0 | phi)."""

    name = "A2_local_uncertainty"
    feature_set = "local_rich"

    def __init__(self, *, seed: int = 42, cv_folds: int = 5) -> None:
        super().__init__(seed=seed, cv_folds=cv_folds)
        self._clf: Any = None

    def _fit_scorers(self, train_bundle: SplitBundle, axis: str) -> None:
        x = train_bundle.feature_matrix(self.small_model, self.feature_set)
        y_err = (train_bundle.models[self.small_model].strict_correct < 0.5).astype(int)
        self._clf = _fit_binary_classifier(x, y_err, seed=self.seed, cv_folds=self.cv_folds)

    def score(self, bundle: SplitBundle) -> np.ndarray:
        x = bundle.feature_matrix(self.small_model, self.feature_set)
        return _predict_positive_prob(self._clf, x)

    def get_frozen_state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "axis": self._fitted_axis,
            "clf": _extract_model_weights(self._clf),
            "thresholds": dict(self._thresholds),
        }


class RescuabilityPolicy(_Base2TierPolicy):
    """A3: Escalate highest predicted net rescue probability P(y_1.5B=0 & y_7B=1 | phi)."""

    name = "A3_rescuability"
    feature_set = "local_rich"

    def __init__(self, *, seed: int = 42, cv_folds: int = 5) -> None:
        super().__init__(seed=seed, cv_folds=cv_folds)
        self._clf: Any = None

    def _fit_scorers(self, train_bundle: SplitBundle, axis: str) -> None:
        x = train_bundle.feature_matrix(self.small_model, self.feature_set)
        y_s = train_bundle.models[self.small_model].strict_correct
        y_l = train_bundle.models[self.large_model].strict_correct
        y_rescue = ((y_s < 0.5) & (y_l >= 0.5)).astype(int)
        self._clf = _fit_binary_classifier(x, y_rescue, seed=self.seed, cv_folds=self.cv_folds)

    def score(self, bundle: SplitBundle) -> np.ndarray:
        x = bundle.feature_matrix(self.small_model, self.feature_set)
        return _predict_positive_prob(self._clf, x)

    def get_frozen_state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "axis": self._fitted_axis,
            "clf": _extract_model_weights(self._clf),
            "thresholds": dict(self._thresholds),
        }


class CostAware2TierPolicy(_Base2TierPolicy):
    """A4 (Ours 2-Tier): Escalate by marginal value s(x) = P_rescue(phi) / C_hw(phi)."""

    name = "A4_cost_aware_2tier"
    feature_set = "local_rich"

    def __init__(
        self,
        *,
        seed: int = 42,
        cv_folds: int = 5,
        cost_floor_ratio: float = 0.05,
        ridge_alphas: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(seed=seed, cv_folds=cv_folds)
        self.cost_floor_ratio = float(cost_floor_ratio)
        self.ridge_alphas = (
            np.logspace(-2, 4, 25) if ridge_alphas is None else np.asarray(ridge_alphas, dtype=float)
        )
        self._rescue_clf: Any = None
        self._cost_reg: Optional[Pipeline] = None
        self._cost_floor: float = 1e-12

    def _fit_scorers(self, train_bundle: SplitBundle, axis: str) -> None:
        x = train_bundle.feature_matrix(self.small_model, self.feature_set)
        y_s = train_bundle.models[self.small_model].strict_correct
        y_l = train_bundle.models[self.large_model].strict_correct
        y_rescue = ((y_s < 0.5) & (y_l >= 0.5)).astype(int)
        self._rescue_clf = _fit_binary_classifier(x, y_rescue, seed=self.seed, cv_folds=self.cv_folds)

        c_large = train_bundle.models[self.large_model].costs[axis]
        self._cost_reg, self._cost_floor = _fit_log_cost_regressor(
            x,
            c_large,
            cv_folds=self.cv_folds,
            alphas=self.ridge_alphas,
            cost_floor_ratio=self.cost_floor_ratio,
        )

    def predict_components(self, bundle: SplitBundle) -> tuple[np.ndarray, np.ndarray]:
        x = bundle.feature_matrix(self.small_model, self.feature_set)
        return self.predict_features(x)

    def predict_features(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score stage-one features without requiring a labeled evaluation bundle."""
        p_rescue = _predict_positive_prob(self._rescue_clf, x)
        assert self._cost_reg is not None
        pred_cost = _predict_cost(self._cost_reg, self._cost_floor, x)
        return p_rescue, pred_cost

    def score(self, bundle: SplitBundle) -> np.ndarray:
        p_rescue, pred_cost = self.predict_components(bundle)
        return p_rescue / pred_cost

    def get_frozen_state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "axis": self._fitted_axis,
            "rescue_clf": _extract_model_weights(self._rescue_clf),
            "cost_reg": _extract_model_weights(self._cost_reg),
            "cost_floor": self._cost_floor,
            "thresholds": dict(self._thresholds),
        }


class CostAware3TierPolicy(BaseRoutingPolicy):
    """A5 (Ours 3-Tier): Sequential `0.5B -> 1.5B -> 7B` with train-only joint (tau_1, tau_2) search."""

    name = "A5_cost_aware_3tier"
    feature_set = "local_rich"

    def __init__(
        self,
        *,
        seed: int = 42,
        cv_folds: int = 5,
        cost_floor_ratio: float = 0.05,
        grid_quantiles: int = 25,
        ridge_alphas: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(seed=seed, cv_folds=cv_folds)
        self.cost_floor_ratio = float(cost_floor_ratio)
        self.grid_quantiles = int(grid_quantiles)
        self.ridge_alphas = (
            np.logspace(-2, 4, 25) if ridge_alphas is None else np.asarray(ridge_alphas, dtype=float)
        )
        self._s1_clf: Any = None
        self._s1_cost_reg: Optional[Pipeline] = None
        self._s1_cost_floor: float = 1e-12
        self._stage2 = CostAware2TierPolicy(
            seed=seed,
            cv_folds=cv_folds,
            cost_floor_ratio=cost_floor_ratio,
            ridge_alphas=self.ridge_alphas,
        )

    def _fit_scorers(self, train_bundle: SplitBundle, axis: str) -> None:
        x0 = train_bundle.feature_matrix("0.5B", self.feature_set)
        y0 = train_bundle.models["0.5B"].strict_correct
        y1 = train_bundle.models["1.5B"].strict_correct
        y2 = train_bundle.models["7B"].strict_correct
        y_s1_rescue = ((y0 < 0.5) & ((y1 >= 0.5) | (y2 >= 0.5))).astype(int)
        self._s1_clf = _fit_binary_classifier(x0, y_s1_rescue, seed=self.seed, cv_folds=self.cv_folds)

        c1 = train_bundle.models["1.5B"].costs[axis]
        self._s1_cost_reg, self._s1_cost_floor = _fit_log_cost_regressor(
            x0,
            c1,
            cv_folds=self.cv_folds,
            alphas=self.ridge_alphas,
            cost_floor_ratio=self.cost_floor_ratio,
        )
        self._stage2._fit_scorers(train_bundle, axis)
        self._stage2._fitted_axis = axis

    def score(self, bundle: SplitBundle) -> tuple[np.ndarray, np.ndarray]:
        x0 = bundle.feature_matrix("0.5B", self.feature_set)
        p1 = _predict_positive_prob(self._s1_clf, x0)
        assert self._s1_cost_reg is not None
        c1_hat = _predict_cost(self._s1_cost_reg, self._s1_cost_floor, x0)
        s1 = p1 / c1_hat
        s2 = self._stage2.score(bundle)
        return s1, s2

    @staticmethod
    def _candidate_grid(scores: np.ndarray, n_quantiles: int) -> list[float]:
        qs = np.linspace(0.0, 1.0, max(3, n_quantiles))
        uniq = sorted({float(v) for v in np.quantile(scores, qs)})
        return [float("-inf"), *uniq, float("inf")]

    def fit(
        self,
        train_bundle: SplitBundle,
        budgets: Sequence[float],
        axis: str,
    ) -> CostAware3TierPolicy:
        self._fitted_axis = axis
        self._fit_scorers(train_bundle, axis)
        s1_tr, s2_tr = self.score(train_bundle)

        unit = train_bundle.cost_unit(axis)
        c0_x = train_bundle.models["0.5B"].costs[axis] / unit
        c1_x = train_bundle.models["1.5B"].costs[axis] / unit
        c2_x = train_bundle.models["7B"].costs[axis] / unit
        y0 = train_bundle.models["0.5B"].strict_correct
        y1 = train_bundle.models["1.5B"].strict_correct
        y2 = train_bundle.models["7B"].strict_correct

        g1 = self._candidate_grid(s1_tr, self.grid_quantiles)
        g2 = self._candidate_grid(s2_tr, self.grid_quantiles)

        # Precompute (cost, acc, t1, t2) on the deterministic train quantile grid once.
        grid_eval: list[tuple[float, float, float, float]] = []
        base_cost = float(np.mean(c0_x))
        for t1 in g1:
            esc1 = s1_tr > t1
            acc_after_1 = np.where(esc1, y1, y0)
            cost_after_1 = c0_x + esc1.astype(np.float64) * c1_x
            for t2 in g2:
                esc2 = esc1 & (s2_tr > t2)
                cost = float(np.mean(cost_after_1 + esc2.astype(np.float64) * c2_x))
                acc = float(np.mean(np.where(esc2, y2, acc_after_1)))
                grid_eval.append((cost, acc, t1, t2))

        self._thresholds = {}
        for budget in budgets:
            b = float(budget)
            if base_cost > b + 1e-12:
                self._thresholds[b] = (False, (float("inf"), float("inf")))
                continue
            feasible_pts = [pt for pt in grid_eval if pt[0] <= b + 1e-12]
            if not feasible_pts:
                self._thresholds[b] = (True, (float("inf"), float("inf")))
                continue
            # Maximize train accuracy; tie-break by lower cost, then deterministic (t1, t2)
            best = max(feasible_pts, key=lambda pt: (pt[1], -pt[0], pt[2], pt[3]))
            self._thresholds[b] = (True, (best[2], best[3]))
        return self

    def route(
        self,
        eval_bundle: SplitBundle,
        budget: float,
        axis: str,
    ) -> CascadeDecisionResult:
        b = float(budget)
        if self._fitted_axis != axis or b not in self._thresholds:
            raise ValueError(
                f"{self.name} was not fitted for axis={axis!r}, budget={b}; call fit() first."
            )
        feasible, (tau1, tau2) = self._thresholds[b]
        y0 = eval_bundle.models["0.5B"].strict_correct
        y1 = eval_bundle.models["1.5B"].strict_correct
        y2 = eval_bundle.models["7B"].strict_correct
        c0 = eval_bundle.models["0.5B"].costs[axis]
        c1 = eval_bundle.models["1.5B"].costs[axis]
        c2 = eval_bundle.models["7B"].costs[axis]

        if not feasible:
            return CascadeDecisionResult(
                method=self.name,
                target_budget_x=b,
                feasible=False,
                escalation_prob=np.zeros(len(y0), dtype=np.float64),
                per_q_acc=y0.copy(),
                per_q_cost=c0.copy(),
                stage_details={
                    "thresholds": [_serialize_threshold(tau1), _serialize_threshold(tau2)],
                    "first_stage_model": "0.5B",
                    "reason": "first_stage_exceeds_budget",
                },
            )

        s1_ev, s2_ev = self.score(eval_bundle)
        esc1 = s1_ev > tau1
        esc2 = esc1 & (s2_ev > tau2)
        per_q_acc = np.where(esc2, y2, np.where(esc1, y1, y0)).astype(np.float64)
        per_q_cost = c0 + esc1.astype(np.float64) * c1 + esc2.astype(np.float64) * c2
        return CascadeDecisionResult(
            method=self.name,
            target_budget_x=b,
            feasible=True,
            escalation_prob=esc2.astype(np.float64),
            per_q_acc=per_q_acc,
            per_q_cost=per_q_cost,
            stage_details={
                "thresholds": [_serialize_threshold(tau1), _serialize_threshold(tau2)],
                "first_stage_model": "0.5B",
                "stage1_escalation_rate": float(np.mean(esc1)),
                "stage2_escalation_rate": float(np.mean(esc2)),
            },
        )

    def get_frozen_state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "axis": self._fitted_axis,
            "stage1_clf": _extract_model_weights(self._s1_clf),
            "stage1_cost_reg": _extract_model_weights(self._s1_cost_reg),
            "stage1_cost_floor": self._s1_cost_floor,
            "stage2": self._stage2.get_frozen_state(),
            "thresholds": dict(self._thresholds),
        }
