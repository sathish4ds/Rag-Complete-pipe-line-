from __future__ import annotations

from typing import Any


def groundedness(
    question: str,
    contexts: list[str],
    answer: str,
    **kwargs: Any,
) -> float:
    """Evaluate groundedness: how much of the answer is grounded in the contexts."""
    if not contexts or not answer:
        return 0.0

    combined_context = " ".join(contexts).lower()
    answer_sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]

    if not answer_sentences:
        return 0.0

    grounded_count = 0
    for sentence in answer_sentences:
        key_phrases = [phrase.strip() for phrase in sentence.split(",") if len(phrase.strip()) > 15]
        if not key_phrases:
            key_phrases = [sentence]

        is_grounded = False
        for phrase in key_phrases:
            phrase_lower = phrase.lower()
            words = [w for w in phrase_lower.split() if len(w) > 3]
            if not words:
                continue
            match_ratio = sum(1 for w in words if w in combined_context) / len(words)
            if match_ratio > 0.4:
                is_grounded = True
                break

        if is_grounded:
            grounded_count += 1

    return grounded_count / len(answer_sentences)
