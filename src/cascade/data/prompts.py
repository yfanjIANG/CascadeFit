"""Shared prompt format applied identically across all model sizes."""

from __future__ import annotations

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def build_messages(problem: str, system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    """Build chat messages for a single math problem."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": problem},
    ]


def build_chat_prompt(problem: str, tokenizer, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Render chat messages via the model's tokenizer chat template."""
    return tokenizer.apply_chat_template(
        build_messages(problem, system_prompt=system_prompt),
        tokenize=False,
        add_generation_prompt=True,
    )
