from __future__ import annotations

from typing import Any

import structlog

from app.llm.base import LLMProvider
from app.prompts.hyde_prompts import HYDE_PROMPT

logger = structlog.get_logger(__name__)


class HyDEGenerator:
    """Hypothetical Document Embeddings (HyDE): generate hypothetical docs for retrieval."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def generate(self, query: str, **kwargs: Any) -> str:
        """Generate a hypothetical answer document."""
        try:
            prompt = HYDE_PROMPT.format(question=query)
            hypothetical = self.llm.generate(prompt, **kwargs)
            logger.info(
                "hyde_generated",
                query=query,
                length=len(hypothetical),
            )
            return hypothetical
        except Exception as e:
            logger.warning("hyde_generation_failed", error=str(e))
            return query
