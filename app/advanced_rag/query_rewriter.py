from __future__ import annotations

from typing import Any

import structlog

from app.llm.base import LLMProvider
from app.prompts.query_rewrite_prompts import REWRITE_PROMPT

logger = structlog.get_logger(__name__)


class QueryRewriter:
    """Rewrite queries to improve retrieval quality."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def rewrite(self, query: str, **kwargs: Any) -> str:
        """Rewrite a query to be more search-friendly."""
        try:
            prompt = REWRITE_PROMPT.format(query=query)
            rewritten = self.llm.generate(prompt, **kwargs).strip()
            logger.info("query_rewritten", original=query, rewritten=rewritten)
            return rewritten
        except Exception as e:
            logger.warning("query_rewrite_failed", error=str(e))
            return query
