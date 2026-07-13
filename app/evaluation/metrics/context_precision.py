from __future__ import annotations

from typing import Any


def context_precision(
    question: str,
    contexts: list[str],
    answer: str,
    **kwargs: Any,
) -> float:
    """Calculate context precision: proportion of relevant context items."""
    if not contexts:
        return 0.0
    question_lower = question.lower()
    answer_lower = answer.lower()
    relevant_count = 0
    for ctx in contexts:
        ctx_lower = ctx.lower()
        if any(word in ctx_lower for word in question_lower.split()[:5]):
            relevant_count += 1
        elif any(word in ctx_lower for word in answer_lower.split()[:5]):
            relevant_count += 1
    return relevant_count / len(contexts)
