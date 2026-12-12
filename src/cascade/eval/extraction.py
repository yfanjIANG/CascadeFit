"""Extract final answers from model solutions with balanced-brace scanning."""

from __future__ import annotations

import re
from typing import Optional

_BOXED_CMD = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])")
_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_PHRASE = re.compile(
    r"(?:final answer|the answer)\s*(?:is|:)\s*\$?([^\n$]+?)\$?(?:\.|\n|$)",
    flags=re.IGNORECASE,
)
_GSM_DATASETS = frozenset({"gsm8k", "gsm8k_test", "gsm8k_train", "gsm8k_train_cal", "gsm_symbolic"})


def _read_braced(text: str, start: int) -> Optional[str]:
    """Return content inside `{...}` starting at `text[start]`, or None if unbalanced."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx]
    return None


def last_boxed(text: Optional[str]) -> Optional[str]:
    """Return content of the last validly closed `\\boxed{...}` or `\\fbox{...}`.

    Handles arbitrary whitespace between `\\boxed` and `{` (e.g., `\\boxed {42}`,
    `\\boxed\\n{42}`) and falls back to earlier validly closed boxes if a trailing
    `\\boxed{...` was left unclosed. Also supports brace-less `\\boxed 5`.
    """
    if not text:
        return None

    matches = list(_BOXED_CMD.finditer(text))
    for match in reversed(matches):
        after = match.end()
        j = after
        while j < len(text) and text[j].isspace():
            j += 1
        if j >= len(text):
            continue
        if text[j] == "{":
            content = _read_braced(text, j)
            if content is not None and content.strip():
                return content.strip()
            # Unclosed or empty box: keep scanning earlier boxes.
            continue
        if j > after:
            # Brace-less form like "\boxed 5$"
            tok = re.match(r"([^\s$]+)", text[j:])
            if tok and tok.group(1).strip():
                return tok.group(1).strip()
    return None


def last_number(text: Optional[str]) -> Optional[str]:
    """Return the last numeric literal in `text`, or None."""
    nums = re.findall(_NUMBER, text or "")
    return nums[-1] if nums else None


def extract_answer_with_method(text: Optional[str], dataset: str) -> tuple[Optional[str], str]:
    """Extract `(answer, extraction_method)` from a solution text.

    Rules in priority order:
      1. Last validly closed `\\boxed{...}` / `\\fbox{...}`.
      2. Explicit phrase (`the answer is ...` / `final answer: ...`).
      3. GSM datasets only: `#### <number>` or the last number in text.
    """
    if not text:
        return None, "none"

    boxed = last_boxed(text)
    if boxed is not None:
        return boxed, "boxed"

    phrase_matches = _PHRASE.findall(text)
    if phrase_matches:
        candidate = phrase_matches[-1].strip()
        if candidate:
            return candidate, "phrase"

    if dataset in _GSM_DATASETS:
        hash_matches = re.findall(r"####\s*(" + _NUMBER + ")", text)
        if hash_matches:
            return hash_matches[-1], "hash"
        num = last_number(text)
        if num is not None:
            return num, "last_number"

    return None, "none"


def extract_answer(text: Optional[str], dataset: str) -> Optional[str]:
    """Extract final answer string (or None) from a solution text."""
    ans, _ = extract_answer_with_method(text, dataset)
    return ans


def gsm8k_gold(answer_field: str) -> str:
    """Extract normalized gold answer from GSM8K `#### <ans>` field."""
    tail = answer_field.split("####")[-1]
    return tail.strip().replace(",", "")
