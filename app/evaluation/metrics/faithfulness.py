from __future__ import annotations

from typing import Any

import structlog
from langchain_core.prompts import ChatPromptTemplate

from app.llm.base import LLMProvider
from app.prompts.evaluation_prompts import FAITHFULNESS_PROMPT

logger = structlog.get_logger(__name__)


def faithfulness(
    question: str,
    contexts: list[str],
    answer: str,
    llm: LLMProvider | None = None,
    **kwargs: Any,
) -> float:
    """Evaluate faithfulness: are all claims supported by context?"""
    if llm is None:
        return _rule_based_faithfulness(contexts, answer)

    context = "\n\n".join(contexts)
    prompt = FAITHFULNESS_PROMPT.format(context=context[:3000], answer=answer)
    try:
        response = llm.generate(prompt).strip().lower()
        if "no unsupported claims" in response or "none" in response:
            return 1.0
        if response.startswith("unsupported claims"):
            return 0.3
        return 0.5
    except Exception:
        return _rule_based_faithfulness(contexts, answer)


def _rule_based_faithfulness(contexts: list[str], answer: str) -> float:
    if not contexts or not answer:
        return 0.0
    combined = " ".join(contexts).lower()
    sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]
    if not sentences:
        return 0.0
    supported = 0
    for sent in sentences:
        words = [w for w in sent.lower().split() if len(w) > 3]
        if not words:
            continue
        if any(w in combined for w in words):
            supported += 1
    return supported / len(sentences)
