"""Mathematical equivalence grading with lossless truncation decoupling."""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Optional

from .extraction import extract_answer_with_method

try:
    from math_verify import parse as _mv_parse, verify as _mv_verify

    HAVE_MATH_VERIFY = True
except Exception:  # pragma: no cover - optional fallback only when uninstalled
    _mv_parse = None
    _mv_verify = None
    HAVE_MATH_VERIFY = False

_UNIT_WORDS = re.compile(r"^[A-Za-z\s\.]+$")
_ENV_BLOCK = re.compile(r"(\\begin\{[^{}]+\}.*?\\end\{[^{}]+\})", flags=re.DOTALL)
_DOUBLE_BS_CMD = re.compile(r"(?<!\\)\\\\(?=[A-Za-z]+)")
_ESCAPED_SPACE = re.compile(r"(?<!\\)\\ ")

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_ALLOWED_NAMES = {"pi": math.pi, "e": math.e}


@dataclass(frozen=True)
class GradeResult:
    """Lossless grading result separating truncation from extracted-answer equivalence."""

    pred: Optional[str]
    extraction_method: str
    grade_method: str
    is_truncated: bool
    extracted_correct: bool
    strict_correct: bool


def _replace_text_blocks(s: str) -> str:
    """Drop pure unit text blocks (`5\\text{ cm}` -> `5`) or unwrap word answers."""
    pattern = re.compile(r"\\(?:text|mbox|mathrm|textbf|textit)\{([^{}]*)\}")
    without_units = pattern.sub(lambda m: "" if _UNIT_WORDS.match(m.group(1)) else m.group(1), s)
    if without_units.strip():
        s = without_units
    return pattern.sub(lambda m: m.group(1), s)


def _fix_fracs_and_sqrt(s: str) -> str:
    """Restore omitted LaTeX braces (`\\frac12` -> `\\frac{1}{2}`, `\\sqrt2` -> `\\sqrt{2}`)."""
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    return s


def _collapse_double_backslashes_outside_envs(s: str) -> str:
    """Collapse accidental `\\\\cmd` outside `\\begin{...}...\\end{...}` while preserving matrix `\\\\`."""
    parts = _ENV_BLOCK.split(s)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside \begin{...}...\end{...}: never destroy row delimiters \\
            out.append(part)
        else:
            out.append(_DOUBLE_BS_CMD.sub(r"\\", part))
    return "".join(out)


def normalize(ans: Optional[str]) -> str:
    """Canonical string form of a mathematical answer, preserving LaTeX matrix `\\\\`."""
    if ans is None:
        return ""
    s = str(ans).strip()
    # Remove spacing commands without eating the second backslash of `\\ `.
    s = _ESCAPED_SPACE.sub("", s)
    for tok in ("\n", "\\!", "\\,", "\\;", "\\:", "~"):
        s = s.replace(tok, "")
    s = _collapse_double_backslashes_outside_envs(s)
    s = s.replace("\\$", "")
    s = s.replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for tok in ("^{\\circ}", "^\\circ", "°", "\\%", "%"):
        s = s.replace(tok, "")
    s = _replace_text_blocks(s)
    if s.count("=") == 1 and "\\begin{" not in s:
        lhs, rhs = s.split("=")
        if len(lhs.strip()) <= 2 and rhs.strip():
            s = rhs
    s = s.replace(" ", "")
    # Base subscript, e.g., "2516_8" or "2516_{8}" -> "2516"
    m = re.fullmatch(r"([0-9A-F]+)_\{?(\d+)\}?", s)
    if m and 2 <= int(m.group(2)) <= 36:
        s = m.group(1)
    s = _fix_fracs_and_sqrt(s)
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}"
    if s.startswith("."):
        s = "0" + s
    s = s.replace("{.", "{0.")
    s = s.rstrip(".")
    return s


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _safe_eval(node.operand)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
        return _ALLOWED_NAMES[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
    ):
        val = _safe_eval(node.args[0])
        if val < 0:
            raise ValueError("sqrt of negative")
        return math.sqrt(val)
    raise ValueError("unsupported expression")


def _latex_to_python(s: str) -> str:
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    frac = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
    sqrt = re.compile(r"\\sqrt\{([^{}]*)\}")
    for _ in range(20):
        new = frac.sub(r"((\1)/(\2))", s)
        new = sqrt.sub(r"sqrt(\1)", new)
        if new == s:
            break
        s = new
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    s = re.sub(r"(?<=[\d)i])(?=[(sp])", "*", s)
    return s


def to_number(ans: str) -> Optional[float]:
    """Evaluate a normalized answer to a finite float, or None."""
    if not ans:
        return None
    s = ans
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        pass
    if "\\" not in s and not re.search(r"[\d.]", s):
        return None
    expr = _latex_to_python(s)
    if re.search(r"[^0-9.+\-*/()a-z ]", expr):
        return None
    try:
        val = _safe_eval(ast.parse(expr, mode="eval"))
        return val if math.isfinite(val) else None
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None


def numbers_equal(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def _split_top_level(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _as_sequence(s: str) -> Optional[tuple[str, list[str]]]:
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        return None
    brackets = ""
    inner = s
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        brackets, inner = s[0] + s[-1], s[1:-1]
    items = _split_top_level(inner)
    if len(items) < 2:
        return None
    return brackets, items


def _math_verify_equal(pred: str, gold: str, timeout_seconds: int = 5) -> bool:
    """Safely invoke `math_verify` with timeout and exception isolation."""
    if not HAVE_MATH_VERIFY or _mv_parse is None or _mv_verify is None:
        return False
    try:
        parsed_gold = _mv_parse(f"${gold}$", parsing_timeout=timeout_seconds)
        parsed_pred = _mv_parse(f"${pred}$", parsing_timeout=timeout_seconds)
        return bool(_mv_verify(parsed_gold, parsed_pred, timeout_seconds=timeout_seconds))
    except TypeError:
        try:
            return bool(_mv_verify(_mv_parse(f"${gold}$"), _mv_parse(f"${pred}$")))
        except Exception:
            return False
    except Exception:
        return False


def is_equiv(
    pred: Optional[str],
    gold: Optional[str],
    *,
    use_math_verify: bool = True,
) -> tuple[bool, str]:
    """Return `(is_equal, deciding_method)`.

    Unlike earlier versions, failed `sequence_ordered` / `sequence_unordered`
    checks fall through to `math_verify` rather than prematurely returning False.
    """
    if pred is None or gold is None or not str(pred).strip():
        return False, "no_answer"

    p, g = normalize(pred), normalize(gold)
    if p == g:
        return True, "string"
    if p.lower() == g.lower() and not re.search(r"\d", p):
        return True, "string_casefold"

    pv, gv = to_number(p), to_number(g)
    if pv is not None and gv is not None:
        return numbers_equal(pv, gv), "numeric"

    ps, gs = _as_sequence(p), _as_sequence(g)
    if ps is not None and gs is not None and len(ps[1]) == len(gs[1]):
        if ps[0] or gs[0]:
            if ps[0] == gs[0] and all(
                is_equiv(a, b, use_math_verify=use_math_verify)[0]
                for a, b in zip(ps[1], gs[1])
            ):
                return True, "sequence_ordered"
        else:
            remaining = list(gs[1])
            matched_all = True
            for a in ps[1]:
                match = next(
                    (b for b in remaining if is_equiv(a, b, use_math_verify=use_math_verify)[0]),
                    None,
                )
                if match is None:
                    matched_all = False
                    break
                remaining.remove(match)
            if matched_all:
                return True, "sequence_unordered"

    if use_math_verify and HAVE_MATH_VERIFY:
        if _math_verify_equal(pred, gold):
            return True, "math_verify"

    return False, "different"


def grade(
    pred: Optional[str],
    gold: str,
    finish_reason: Optional[str] = None,
    *,
    extraction_method: str = "provided",
    use_math_verify: bool = True,
) -> GradeResult:
    """Grade an extracted answer while decoupling truncation from answer equivalence."""
    is_truncated = finish_reason == "length"
    ok, method = is_equiv(pred, gold, use_math_verify=use_math_verify)
    extracted_correct = bool(ok)
    strict_correct = False if is_truncated else extracted_correct
    return GradeResult(
        pred=pred,
        extraction_method=extraction_method,
        grade_method=method,
        is_truncated=is_truncated,
        extracted_correct=extracted_correct,
        strict_correct=strict_correct,
    )


def grade_solution(
    raw_text: Optional[str],
    gold: str,
    dataset: str,
    finish_reason: Optional[str] = None,
    *,
    use_math_verify: bool = True,
) -> GradeResult:
    """Extract final answer from raw model output and grade it losslessly."""
    pred, extraction_method = extract_answer_with_method(raw_text, dataset)
    return grade(
        pred,
        gold,
        finish_reason=finish_reason,
        extraction_method=extraction_method,
        use_math_verify=use_math_verify,
    )


def canonical_key(pred: Optional[str]) -> Optional[str]:
    """Fast pre-grouping key for voting.

    Normalizes `-0.0` (and values with `abs(v) < 1e-12`) to `+0.0` so negative
    zero never splits voting buckets, and retains high precision so distinct
    near-zero numbers are not collapsed across tolerance boundaries.
    """
    if pred is None or not str(pred).strip():
        return None
    s = normalize(pred)
    if not s:
        return None
    v = to_number(s)
    if v is not None:
        if abs(v) < 1e-12:
            v = 0.0
        # Ensure +0.0 (never "-0.000000")
        if v == 0.0:
            return "num:0.000000"
        return f"num:{v:.12g}"
    return "str:" + s
