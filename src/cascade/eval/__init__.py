"""Answer extraction, equivalence grading, and invariant-preserving majority voting."""

from __future__ import annotations

from .extraction import extract_answer, extract_answer_with_method, gsm8k_gold, last_boxed, last_number
from .grader import HAVE_MATH_VERIFY, GradeResult, canonical_key, grade, grade_solution, is_equiv, normalize, numbers_equal, to_number
from .voting import (
    SamplePool,
    build_sample_pools,
    cluster_predictions,
    expected_vote_accuracy,
    paired_vote_and_oracle,
    subset_oracle_pass,
    subset_vote_correctness,
    vote_matrix,
)

__all__ = [
    "HAVE_MATH_VERIFY",
    "GradeResult",
    "SamplePool",
    "build_sample_pools",
    "canonical_key",
    "cluster_predictions",
    "expected_vote_accuracy",
    "extract_answer",
    "extract_answer_with_method",
    "grade",
    "grade_solution",
    "gsm8k_gold",
    "is_equiv",
    "last_boxed",
    "last_number",
    "normalize",
    "numbers_equal",
    "paired_vote_and_oracle",
    "subset_oracle_pass",
    "subset_vote_correctness",
    "to_number",
    "vote_matrix",
]
