"""Evaluation invariant, bug-regression, and anti-leakage tests."""

from __future__ import annotations

import numpy as np
import pytest

from cascade.data.loaders import (
    assert_disjoint,
    build_gsm8k_calibration,
    build_math_calibration,
    deduplicate_against,
)
from cascade.eval.extraction import extract_answer, extract_answer_with_method, gsm8k_gold, last_boxed
from cascade.eval.grader import (
    HAVE_MATH_VERIFY,
    GradeResult,
    canonical_key,
    grade,
    grade_solution,
    is_equiv,
    normalize,
)
from cascade.eval.voting import (
    SamplePool,
    build_sample_pools,
    cluster_predictions,
    paired_vote_and_oracle,
    subset_oracle_pass,
    subset_vote_correctness,
)

# ---------------------------------------------------------------------------
# Bug Fix 1: Eliminate cross-sample OR contamination in voting
# ---------------------------------------------------------------------------
def test_bugfix1_no_or_pollution_at_float_rounding_boundary():
    """Two answers colliding under round(v, 6) (0 vs 0.0000004) must preserve vote@1 == oracle@1."""
    gold = "0"
    g0 = grade("0.0000004", gold, finish_reason="stop")
    g1 = grade("0", gold, finish_reason="stop")
    assert g0.strict_correct is False
    assert g1.strict_correct is True

    rows = [
        {"model": "1.5B", "question_id": "q1", "sample_idx": 0, "pred": g0.pred,
         "strict_correct": g0.strict_correct, "is_truncated": g0.is_truncated},
        {"model": "1.5B", "question_id": "q1", "sample_idx": 1, "pred": g1.pred,
         "strict_correct": g1.strict_correct, "is_truncated": g1.is_truncated},
    ]
    pool = build_sample_pools(rows)[("1.5B", "q1")]
    rng = np.random.default_rng(42)
    vote1, oracle1 = paired_vote_and_oracle(pool, 1, rng)
    assert vote1 == pytest.approx(0.5, abs=0.0)
    assert oracle1 == pytest.approx(0.5, abs=0.0)
    assert vote1 == oracle1


def test_bugfix1_forced_cluster_collision_still_preserves_invariants():
    """Even if two samples with opposite correctness share a cluster_id, vote@1 == oracle@1."""
    pool = SamplePool(
        cluster_ids=np.array([0, 0, 1, -1], dtype=int),
        sample_correct=np.array([False, True, False, False], dtype=bool),
        cluster_reps=("0.0000004", "3"),
    )
    rng = np.random.default_rng(0)
    vote1, oracle1 = paired_vote_and_oracle(pool, 1, rng)
    assert vote1 == oracle1 == 0.25

    for n in (1, 2, 3, 4):
        v, o = paired_vote_and_oracle(pool, n, rng, n_subsets=200)
        assert v <= o + 1e-15


@pytest.mark.parametrize("seed", [0, 7, 17, 42, 123])
def test_bugfix1_randomized_property_vote_le_oracle_and_exact_at_1(seed: int):
    """Across diverse random pools, majority_vote@1 == oracle@1 and majority_vote@n <= oracle@n."""
    rng = np.random.default_rng(seed)
    for _ in range(30):
        m = int(rng.integers(4, 20))
        n_clusters = int(rng.integers(1, 6))
        cluster_ids = rng.integers(-1, n_clusters, size=m)
        # Ensure invalid (-1) samples are strictly False, valid samples can have arbitrary correctness
        raw_correct = rng.random(m) < rng.uniform(0.05, 0.95)
        sample_correct = np.where(cluster_ids >= 0, raw_correct, False)
        pool = SamplePool(
            cluster_ids=cluster_ids,
            sample_correct=sample_correct,
            cluster_reps=tuple(f"c{i}" for i in range(n_clusters)),
        )
        # Exact invariant at n=1
        v1, o1 = paired_vote_and_oracle(pool, 1, rng)
        assert v1 == o1

        # Exact subset-level invariant for every drawn subset at multiple n
        for n in (1, 2, min(4, m), m):
            for _ in range(15):
                idx = np.arange(m) if n == m else rng.choice(m, size=n, replace=False)
                vs = subset_vote_correctness(pool, idx)
                os_ = subset_oracle_pass(pool, idx)
                assert 0.0 <= vs <= os_ + 1e-15
                if n == 1:
                    assert vs == os_


# ---------------------------------------------------------------------------
# Bug Fix 2: sequence_ordered / sequence_unordered fallback to math_verify
# ---------------------------------------------------------------------------
def test_bugfix2_math_verify_is_installed():
    """Confirm math-verify==0.9.0 is active in the test environment (no silent skip)."""
    assert HAVE_MATH_VERIFY is True


def test_bugfix2_sequence_falls_back_to_math_verify():
    """Symbolic tuples and intervals that fail literal sequence matching fall back to math_verify."""
    ok_interval, method_interval = is_equiv("(-\\infty, \\frac{6}{2}]", "(-\\infty, 3]", use_math_verify=True)
    assert ok_interval is True
    assert method_interval in ("sequence_ordered", "math_verify")

    # Fails without math_verify, succeeds via math_verify fallback
    assert is_equiv("(1+x, 2*x)", "(x+1, 2x)", use_math_verify=False)[0] is False
    ok_tuple, method_tuple = is_equiv("(1+x, 2*x)", "(x+1, 2x)", use_math_verify=True)
    assert ok_tuple is True
    assert method_tuple in ("sequence_ordered", "math_verify")

    assert is_equiv("x+1, 2*x", "2x, 1+x", use_math_verify=False)[0] is False
    ok_unordered, method_unordered = is_equiv("x+1, 2*x", "2x, 1+x", use_math_verify=True)
    assert ok_unordered is True
    assert method_unordered in ("sequence_unordered", "math_verify")

    # Truly inequivalent ordered tuples & mismatched interval brackets must stay False.
    assert is_equiv("(2, -3)", "(-3, 2)", use_math_verify=True)[0] is False
    assert is_equiv("[1, 2)", "(1, 2)", use_math_verify=True)[0] is False


# ---------------------------------------------------------------------------
# Bug Fix 3: Negative zero normalization & symbolic equivalence clustering
# ---------------------------------------------------------------------------
def test_bugfix3_negative_zero_normalized_and_merged():
    for expr in ("-0", "-0.0", "-0.000000", "-1e-13", "0", "0.0"):
        key = canonical_key(expr)
        assert key == "num:0.000000", f"{expr!r} -> {key!r}"
        assert "-0.000000" not in key

    cids, _ = cluster_predictions(["-0.0", "0", "0.0", "-0"], [True, True, True, True])
    assert len(set(cids.tolist())) == 1


def test_bugfix3_symbolic_and_unordered_set_clustering():
    """Equivalent non-numeric expressions and unordered sets merge into one voting cluster."""
    # Symbolic algebraic equivalence: \frac{1}{2}x vs \frac{x}{2}
    cids_sym, _ = cluster_predictions(
        ["\\frac{1}{2}x", "\\frac{x}{2}", "2x"],
        [True, True, True],
        use_math_verify=True,
    )
    assert cids_sym[0] == cids_sym[1]
    assert cids_sym[0] != cids_sym[2]

    # Unordered solution list equivalence: "1, 2" vs "2, 1"
    cids_set, _ = cluster_predictions(
        ["1, 2", "2, 1", "1, 3"],
        [True, True, True],
        use_math_verify=True,
    )
    assert cids_set[0] == cids_set[1]
    assert cids_set[0] != cids_set[2]


# ---------------------------------------------------------------------------
# Bug Fix 4: \boxed whitespace, unclosed trailing box fallback, LaTeX matrix \\
# ---------------------------------------------------------------------------
def test_bugfix4_boxed_whitespace_and_unclosed_fallback():
    assert last_boxed("Therefore \\boxed {42}.") == "42"
    assert last_boxed("Therefore \\boxed\n  {42}.") == "42"
    assert last_boxed("Wait: \\boxed{7}, let me double check \\boxed{99") == "7"
    assert last_boxed("\\boxed{3") is None
    assert last_boxed("\\boxed 5$") == "5"
    assert last_boxed("a \\boxed{1} b \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"


def test_bugfix4_latex_matrix_row_delimiter_preserved():
    pred = r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"
    gold = r"\begin{pmatrix}1&2\\3&4\end{pmatrix}"
    assert r"\\" in normalize(pred)
    ok, _ = is_equiv(pred, gold, use_math_verify=True)
    assert ok is True


# ---------------------------------------------------------------------------
# Bug Fix 5: Lossless truncation decoupling
# ---------------------------------------------------------------------------
def test_bugfix5_truncation_decoupled_from_extracted_correctness():
    raw_hit_limit = "Step 1: 2 + 2 = 4. So the answer is \\boxed{4}.WaitWaitWait..."
    res = grade_solution(raw_hit_limit, "4", dataset="math500", finish_reason="length")
    assert isinstance(res, GradeResult)
    assert res.pred == "4"
    assert res.extraction_method == "boxed"
    assert res.is_truncated is True
    assert res.extracted_correct is True
    assert res.strict_correct is False

    res_ok = grade_solution(raw_hit_limit, "4", dataset="math500", finish_reason="stop")
    assert res_ok.is_truncated is False
    assert res_ok.extracted_correct is True
    assert res_ok.strict_correct is True


# ---------------------------------------------------------------------------
# Core grading & extraction regressions
# ---------------------------------------------------------------------------
EQUIV_CASES = [
    ("\\frac{1}{2}", "0.5", True),
    ("\\dfrac12", "\\frac{1}{2}", True),
    ("1/2", "\\frac12", True),
    ("10\\%", "10", True),
    ("x=3", "3", True),
    ("\\$18.90", "18.9", True),
    ("1,000", "1000", True),
    ("3\\sqrt{2}", "\\sqrt{18}", True),
    ("3\\sqrt2", "3\\sqrt{2}", True),
    ("(1, 2)", "(1,2)", True),
    ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})", True),
    ("90^\\circ", "90", True),
    ("5\\text{ cm}", "5", True),
    ("12", "12\\text{ dollars}", True),
    ("-\\frac{1}{3}", "\\frac{-1}{3}", True),
    ("18.00", "18", True),
    ("2, -3", "-3, 2", True),
    ("(2,-3)", "(-3,2)", False),
    ("[1,2)", "(1,2)", False),
    ("\\text{Monday}", "Monday", True),
    ("\\frac{\\pi}{2}", "\\frac{1}{2}\\pi", True),
    ("2516", "2516_8", True),
    ("2516_{8}", "2516_8", True),
    ("4325", "2516_8", False),
    ("x_1", "x_2", False),
    (None, "3", False),
    ("", "3", False),
]


def test_core_equivalence_regressions():
    for pred, gold, expected in EQUIV_CASES:
        got, method = is_equiv(pred, gold, use_math_verify=False)
        assert got == expected, f"{pred!r} vs {gold!r}: got {got} via {method}"


def test_extract_answer_fallbacks_and_gsm8k_gold():
    assert extract_answer_with_method("The answer is 42.", "gsm8k_test") == ("42", "phrase")
    assert extract_answer("so 3 bags and 15 apples", "gsm8k_test") == "15"
    assert extract_answer("no box, just 5", "math500") is None
    assert gsm8k_gold("He has 3 + 4 = 7 ... #### 1,250") == "1250"


# ---------------------------------------------------------------------------
# Anti-leakage deduplication tests for loaders.py
# ---------------------------------------------------------------------------
def test_loaders_deduplication_and_leakage_assertion():
    eval_math = [
        {"question_id": "math500-1", "problem": "Solve 2x + 3 = 7.", "answer": "2", "difficulty": 1},
        {"question_id": "math500-2", "problem": "Compute 5!.", "answer": "120", "difficulty": 2},
    ]
    train_math = [
        # Exact text duplicate (different whitespace & case)
        {"question_id": "train-dup-text", "problem": "  solve   2x + 3 = 7. ", "answer": "2", "difficulty": 1},
        # Exact ID duplicate
        {"question_id": "math500-2", "problem": "Different wording altogether.", "answer": "120", "difficulty": 2},
    ]
    # Add 5 clean problems per level 1..5
    for lv in range(1, 6):
        for i in range(5):
            train_math.append(
                {
                    "question_id": f"train-l{lv}-{i}",
                    "problem": f"Unique training problem level {lv} index {i}.",
                    "answer": str(i),
                    "difficulty": lv,
                }
            )

    cleaned = deduplicate_against(train_math, eval_math)
    cleaned_ids = {r["question_id"] for r in cleaned}
    assert "train-dup-text" not in cleaned_ids
    assert "math500-2" not in cleaned_ids
    assert len(cleaned) == 25

    cal_math = build_math_calibration(train_math, eval_math, sample_size=10, levels=(1, 2, 3, 4, 5), seed=17)
    assert len(cal_math) == 10
    assert_disjoint(cal_math, eval_math)

    # Inject leakage and verify assert_disjoint raises ValueError
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_disjoint(cal_math + [train_math[0]], eval_math)

    # GSM8K calibration deduplication
    eval_gsm = [{"question_id": "gsm-test-0", "problem": "Alice has 3 apples.", "answer": "3"}]
    train_gsm = [
        {"question_id": "gsm-tr-dup", "problem": "alice has  3 apples.", "answer": "3"},
        *[
            {"question_id": f"gsm-tr-{i}", "problem": f"Bob buys {i} oranges.", "answer": str(i)}
            for i in range(10)
        ],
    ]
    cal_gsm = build_gsm8k_calibration(train_gsm, eval_gsm, sample_size=6, seed=17)
    assert len(cal_gsm) == 6
    assert_disjoint(cal_gsm, eval_gsm)
