from __future__ import annotations

from typing import Any


def answer_relevancy(
    question: str,
    contexts: list[str],
    answer: str,
    **kwargs: Any,
) -> float:
    """Evaluate answer relevancy: how well the answer addresses the question."""
    if not question or not answer:
        return 0.0

    question_words = set(question.lower().split())
    answer_words = set(answer.lower().split())

    if not question_words or not answer_words:
        return 0.0

    overlap = len(question_words & answer_words)
    total = len(question_words)
    return overlap / total if total > 0 else 0.0
