"""Zero-label online Lagrangian dual budget controller for OOD single-pass cascades."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from .baselines import CascadeDecisionResult
from .policy import CostAware2TierPolicy, SplitBundle


@dataclass(frozen=True)
class OnlineDualConfig:
    """Hyperparameters for online dual ascent budget control."""

    eta_0: float = 0.35
    t_0: float = 10.0
    lambda_min: float = 0.0
    lambda_max: float = 10.0
    n_permutations: int = 5
    permutation_seed: int = 42
    schedule: str = "decay"

    def update(self, lam: float, initial: float, t: int, error: float, debt: float) -> float:
        """Update after observing a request's realized normalized cost."""
        eta = self.eta_0 / math.sqrt(self.t_0 + (0 if self.schedule == "constant" else t))
        value = initial + eta * debt if self.schedule == "anchor" else lam + eta * error
        return min(self.lambda_max, max(self.lambda_min, value))

    def __post_init__(self) -> None:
        if self.schedule not in {"decay", "constant", "anchor"}:
            raise ValueError(f"Unknown schedule {self.schedule!r}")
        if self.eta_0 <= 0.0:
            raise ValueError(f"eta_0 must be positive, got {self.eta_0}")
        if self.t_0 <= 0.0:
            raise ValueError(f"t_0 must be positive, got {self.t_0}")
        if self.lambda_min < 0.0 or self.lambda_max <= self.lambda_min:
            raise ValueError(
                f"Require 0 <= lambda_min < lambda_max, got [{self.lambda_min}, {self.lambda_max}]"
            )
        if self.n_permutations <= 0:
            raise ValueError(f"n_permutations must be positive, got {self.n_permutations}")


@dataclass(frozen=True)
class OnlineDualStreamTrace:
    """Full deterministic execution trace for one unlabeled online stream pass."""

    order: np.ndarray               # shape (N,), permutation of [0..N-1]
    escalate_mask: np.ndarray       # shape (N,), float64 in {0.0, 1.0} aligned to bundle order
    per_q_cost: np.ndarray          # shape (N,), raw cost aligned to bundle order
    per_q_acc: np.ndarray           # shape (N,), realized correctness aligned to bundle order
    lambda_trajectory: np.ndarray   # shape (N+1,), dual multiplier trajectory along stream
    initial_lambda: float
    final_lambda: float
    realized_cost_train_x: float
    realized_cost_eval_x: float
    realized_acc: float
    escalation_rate: float


class OnlineDualBudgetController:
    """Zero-label online dual controller wrapping a frozen `CostAware2TierPolicy` (A4).

    At streaming step `t` for unlabeled query `x_t`:
      1. Escalate iff `P_rescue(x_t) - lambda_t * c_hat_hw(x_t) > 0`, where `P_rescue` and
         normalized `c_hat_hw = C_hat_raw / train_cost_unit` are 100% frozen from `train_cal`.
      2. Update dual multiplier purely from realized normalized cost `c_t` vs target budget `B`:
         `lambda_{t+1} = clip(lambda_t + eta_t * (c_t - B), lambda_min, lambda_max)`,
         with `eta_t = eta_0 / sqrt(t + t_0)`.
      3. Never accesses `correct`, `gold`, or any evaluation label during routing or updates.
    """

    name: str = "A4_online_dual"
    small_model: str = "1.5B"
    large_model: str = "7B"

    def __init__(
        self,
        policy: Optional[CostAware2TierPolicy] = None,
        *,
        config: Optional[OnlineDualConfig] = None,
        seed: int = 42,
        cv_folds: int = 5,
        cost_floor_ratio: float = 0.05,
        ridge_alphas: Optional[np.ndarray] = None,
    ) -> None:
        self.policy = (
            policy
            if policy is not None
            else CostAware2TierPolicy(
                seed=seed,
                cv_folds=cv_folds,
                cost_floor_ratio=cost_floor_ratio,
                ridge_alphas=ridge_alphas,
            )
        )
        self.config = config if config is not None else OnlineDualConfig(permutation_seed=seed)
        self._fitted_axis: Optional[str] = None
        self._train_cost_unit: Optional[float] = None
        self._initial_lambdas: dict[float, tuple[bool, float]] = {}

    def attach_fitted_policy(
        self,
        policy: CostAware2TierPolicy,
        train_bundle: SplitBundle,
        axis: str,
    ) -> OnlineDualBudgetController:
        """Bind an already-fitted frozen `CostAware2TierPolicy` without refitting its heads."""
        if policy._fitted_axis != axis or not policy._thresholds:
            raise ValueError(f"Policy must be fitted on axis={axis!r} before attaching")
        self.policy = policy
        self._fitted_axis = axis
        self._train_cost_unit = train_bundle.cost_unit(axis)
        self._freeze_initial_lambdas()
        return self

    def fit(
        self,
        train_bundle: SplitBundle,
        budgets: Sequence[float],
        axis: str,
    ) -> OnlineDualBudgetController:
        """Fit the underlying A4 heads and freeze initial dual multipliers strictly on `train_bundle`."""
        self.policy.fit(train_bundle, budgets=budgets, axis=axis)
        self._fitted_axis = axis
        self._train_cost_unit = train_bundle.cost_unit(axis)
        self._freeze_initial_lambdas()
        return self

    def _freeze_initial_lambdas(self) -> None:
        assert self._train_cost_unit is not None
        cfg = self.config
        self._initial_lambdas = {}
        for budget, (feasible, tau_raw) in self.policy._thresholds.items():
            b = float(budget)
            if not feasible:
                self._initial_lambdas[b] = (False, float(cfg.lambda_max))
            elif math.isinf(tau_raw):
                lam0 = cfg.lambda_max if tau_raw > 0.0 else cfg.lambda_min
                self._initial_lambdas[b] = (True, float(lam0))
            else:
                lam0 = float(np.clip(tau_raw * self._train_cost_unit, cfg.lambda_min, cfg.lambda_max))
                self._initial_lambdas[b] = (True, lam0)

    def get_frozen_state(self) -> dict[str, Any]:
        """Return exact frozen A4 weights, train cost unit, and initial dual multipliers."""
        return {
            "name": self.name,
            "axis": self._fitted_axis,
            "train_cost_unit": self._train_cost_unit,
            "initial_lambdas": dict(self._initial_lambdas),
            "config": {
                "eta_0": self.config.eta_0,
                "schedule": self.config.schedule,
                "t_0": self.config.t_0,
                "lambda_min": self.config.lambda_min,
                "lambda_max": self.config.lambda_max,
                "n_permutations": self.config.n_permutations,
                "permutation_seed": self.config.permutation_seed,
            },
            "base_policy": self.policy.get_frozen_state(),
        }

    def run_stream(
        self,
        eval_bundle: SplitBundle,
        *,
        budget: float,
        axis: str,
        stream_order: Optional[Sequence[int]] = None,
        stream_seed: Optional[int] = None,
    ) -> OnlineDualStreamTrace:
        """Execute one strictly zero-label online pass over `eval_bundle`."""
        b = float(budget)
        if self._fitted_axis != axis or self._train_cost_unit is None or b not in self._initial_lambdas:
            raise ValueError(
                f"{self.name} was not fitted for axis={axis!r}, budget={b}; call fit() or attach_fitted_policy() first."
            )

        cfg = self.config
        train_unit = self._train_cost_unit
        eval_unit = eval_bundle.cost_unit(axis)
        feasible, lam0 = self._initial_lambdas[b]

        c_small = eval_bundle.models[self.small_model].costs[axis]
        c_large = eval_bundle.models[self.large_model].costs[axis]
        n = len(c_small)

        if stream_order is not None:
            order = np.asarray(stream_order)
            if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order, axis=None), np.arange(n)) or order.shape != (n,):
                raise ValueError(f"stream_order must be a permutation of 0..{n - 1}")
        else:
            use_seed = cfg.permutation_seed if stream_seed is None else int(stream_seed)
            order = np.random.default_rng(use_seed).permutation(n)

        escalate_mask = np.zeros(n, dtype=np.float64)
        per_q_cost = c_small.astype(np.float64).copy()
        lam_traj = np.empty(n + 1, dtype=np.float64)

        if not feasible:
            lam_traj.fill(lam0)
        else:
            # Strictly stage-1 feature predictions (zero label access)
            p_rescue, pred_cost_raw = self.policy.predict_components(eval_bundle)
            pred_cost_x = pred_cost_raw / train_unit

            debt = 0.0
            lam = float(lam0)
            lam_traj[0] = lam
            for t in range(n):
                idx = int(order[t])
                esc = 1.0 if (float(p_rescue[idx]) - lam * float(pred_cost_x[idx]) > 0.0) else 0.0
                escalate_mask[idx] = esc
                raw_cost_t = float(c_small[idx]) + esc * float(c_large[idx])
                per_q_cost[idx] = raw_cost_t

                # Strictly zero-label dual ascent step using normalized realized cost vs target B
                c_norm_t = raw_cost_t / train_unit
                debt += c_norm_t - b
                lam = cfg.update(lam, lam0, t, c_norm_t - b, debt)
                lam_traj[t + 1] = lam

        # Labels are read ONLY AFTER all N online routing decisions have been finalized
        y_small = eval_bundle.models[self.small_model].strict_correct
        y_large = eval_bundle.models[self.large_model].strict_correct
        per_q_acc = y_small + escalate_mask * (y_large - y_small)

        return OnlineDualStreamTrace(
            order=order,
            escalate_mask=escalate_mask,
            per_q_cost=per_q_cost,
            per_q_acc=per_q_acc,
            lambda_trajectory=lam_traj,
            initial_lambda=float(lam_traj[0]),
            final_lambda=float(lam_traj[-1]),
            realized_cost_train_x=float(np.mean(per_q_cost) / train_unit),
            realized_cost_eval_x=float(np.mean(per_q_cost) / eval_unit),
            realized_acc=float(np.mean(per_q_acc)),
            escalation_rate=float(np.mean(escalate_mask)),
        )

    def route(
        self,
        eval_bundle: SplitBundle,
        budget: float,
        axis: str,
    ) -> CascadeDecisionResult:
        """Route `eval_bundle` online and attach multi-permutation robustness diagnostics."""
        b = float(budget)
        if self._fitted_axis != axis or self._train_cost_unit is None or b not in self._initial_lambdas:
            raise ValueError(
                f"{self.name} was not fitted for axis={axis!r}, budget={b}; call fit() or attach_fitted_policy() first."
            )

        cfg = self.config
        feasible, _ = self._initial_lambdas[b]
        seeds = [cfg.permutation_seed + k for k in range(cfg.n_permutations)]
        traces = [
            self.run_stream(eval_bundle, budget=b, axis=axis, stream_seed=s)
            for s in seeds
        ]
        primary = traces[0]

        n = len(eval_bundle.question_ids)
        id_trace = self.run_stream(
            eval_bundle,
            budget=b,
            axis=axis,
            stream_order=np.arange(n, dtype=int),
        )

        perm_costs = np.array([tr.realized_cost_eval_x for tr in traces], dtype=np.float64)
        perm_train_costs = np.array([tr.realized_cost_train_x for tr in traces], dtype=np.float64)
        perm_accs = np.array([tr.realized_acc for tr in traces], dtype=np.float64)
        perm_escs = np.array([tr.escalation_rate for tr in traces], dtype=np.float64)
        perm_errs = perm_costs - b

        stage_details: dict[str, Any] = {
            "first_stage_model": self.small_model,
            "initial_lambda": primary.initial_lambda,
            "final_lambda": primary.final_lambda,
            "min_lambda": float(np.min(primary.lambda_trajectory)),
            "max_lambda": float(np.max(primary.lambda_trajectory)),
            "train_cost_unit": float(self._train_cost_unit),
            "realized_cost_train_unit_x": primary.realized_cost_train_x,
            "schedule": cfg.schedule,
            "eta_0": cfg.eta_0,
            "t_0": cfg.t_0,
            "lambda_min": cfg.lambda_min,
            "lambda_max": cfg.lambda_max,
            "permutation_robustness": {
                "n_permutations": cfg.n_permutations,
                "seeds": seeds,
                "mean_realized_cost_x": float(np.mean(perm_costs)),
                "std_realized_cost_x": float(np.std(perm_costs, ddof=0)),
                "mean_realized_cost_train_x": float(np.mean(perm_train_costs)),
                "std_realized_cost_train_x": float(np.std(perm_train_costs, ddof=0)),
                "mean_budget_error_x": float(np.mean(perm_errs)),
                "std_budget_error_x": float(np.std(perm_errs, ddof=0)),
                "mean_acc": float(np.mean(perm_accs)),
                "std_acc": float(np.std(perm_accs, ddof=0)),
                "mean_escalation_rate": float(np.mean(perm_escs)),
                "std_escalation_rate": float(np.std(perm_escs, ddof=0)),
                "identity_order_realized_cost_x": id_trace.realized_cost_eval_x,
                "identity_order_budget_error_x": float(id_trace.realized_cost_eval_x - b),
                "identity_order_acc": id_trace.realized_acc,
            },
        }
        if not feasible:
            stage_details["reason"] = "first_stage_exceeds_budget"

        return CascadeDecisionResult(
            method=self.name,
            target_budget_x=b,
            feasible=feasible,
            escalation_prob=primary.escalate_mask,
            per_q_acc=primary.per_q_acc,
            per_q_cost=primary.per_q_cost,
            stage_details=stage_details,
        )
