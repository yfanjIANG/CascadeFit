"""Routing features, baselines, zero-leakage policies, evaluation, and bootstrap statistics."""

from __future__ import annotations

from .baselines import (
    CascadeDecisionResult,
    ConsistencyCascadeBaseline,
    OracleCascade,
    StaticFrontier,
    StaticPolicyPoint,
)
from .controller import (
    OnlineDualBudgetController,
    OnlineDualConfig,
    OnlineDualStreamTrace,
)
from .evaluator import (
    build_static_frontier_for_bundle,
    evaluate_decision,
    load_sample_pool_for_bundle,
    load_split_bundle,
)
from .features import (
    FEATURE_SETS,
    LOCAL_RICH_FEATURES,
    NAIVE_FEATURES,
    build_feature_matrix,
    extract_single_pass_features,
    recompute_window_features_from_traces,
)
from .policy import (
    BaseRoutingPolicy,
    CostAware2TierPolicy,
    CostAware3TierPolicy,
    LocalUncertaintyPolicy,
    ModelSplitData,
    NaiveNLLPolicy,
    RescuabilityPolicy,
    SplitBundle,
)
from .stats import N_BOOT, bootstrap, gap_difference, paired_bootstrap_diff, paired_diff, wilson_ci

__all__ = [
    "BaseRoutingPolicy",
    "CascadeDecisionResult",
    "ConsistencyCascadeBaseline",
    "CostAware2TierPolicy",
    "CostAware3TierPolicy",
    "FEATURE_SETS",
    "LOCAL_RICH_FEATURES",
    "LocalUncertaintyPolicy",
    "ModelSplitData",
    "NAIVE_FEATURES",
    "N_BOOT",
    "NaiveNLLPolicy",
    "OnlineDualBudgetController",
    "OnlineDualConfig",
    "OnlineDualStreamTrace",
    "OracleCascade",
    "RescuabilityPolicy",
    "SplitBundle",
    "StaticFrontier",
    "StaticPolicyPoint",
    "bootstrap",
    "build_feature_matrix",
    "build_static_frontier_for_bundle",
    "evaluate_decision",
    "extract_single_pass_features",
    "gap_difference",
    "load_sample_pool_for_bundle",
    "load_split_bundle",
    "paired_bootstrap_diff",
    "paired_diff",
    "recompute_window_features_from_traces",
    "wilson_ci",
]
