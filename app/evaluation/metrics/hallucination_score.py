from __future__ import annotations

from typing import Any

import structlog
from langchain_core.prompts import ChatPromptTemplate

from app.llm.base import LLMProvider
from app.prompts.evaluation_prompts import HALLUCINATION_PROMPT

logger = structlog.get_logger(__name__)


def hallucination_score(
    question: str,
    contexts: list[str],
    answer: str,
    llm: LLMProvider | None = None,
    **kwargs: Any,
) -> float:
    """Score hallucination: 0 = no hallucination, 1 = fully hallucinated."""
    if not contexts or not answer:
        return 1.0

    if llm:
        context = "\n\n".join(contexts)
        prompt = HALLUCINATION_PROMPT.format(context=context[:3000], answer=answer)
        try:
            response = llm.generate(prompt).strip().lower()
            if "no hallucination" in response or "none" in response:
                return 0.0
            lines = response.split("\n")
            hallucinations = [l for l in lines if l.strip() and not l.startswith("none")]
            count = len(hallucinations)
            return min(count / 5.0, 1.0)
        except Exception:
            pass

    combined = " ".join(contexts).lower()
    answer_sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 15]

    if not answer_sentences:
        return 0.5

    hallucinated = 0
    for sent in answer_sentences:
        words = [w for w in sent.lower().split() if len(w) > 3]
        if not words:
            continue
        if not any(w in combined for w in words):
            hallucinated += 1

    return hallucinated / len(answer_sentences)
