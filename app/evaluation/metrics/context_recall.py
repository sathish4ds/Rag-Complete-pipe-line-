from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def context_recall(
    question: str,
    contexts: list[str],
    answer: str,
    **kwargs: Any,
) -> float:
    """Calculate context recall: proportion of answer information in contexts."""
    if not contexts or not answer:
        return 0.0

    answer_sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]
    if not answer_sentences:
        return 0.0

    combined_context = " ".join(contexts).lower()
    supported = 0
    for sentence in answer_sentences:
        words = [w for w in sentence.lower().split() if len(w) > 3]
        if not words:
            continue
        matches = sum(1 for w in words if w in combined_context)
        if matches / len(words) > 0.5:
            supported += 1

    return supported / len(answer_sentences) if answer_sentences else 0.0
