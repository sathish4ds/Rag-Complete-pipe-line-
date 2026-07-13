from __future__ import annotations

from typing import Any

import structlog

from app.llm.base import LLMProvider
from app.prompts.query_rewrite_prompts import MULTI_QUERY_PROMPT

logger = structlog.get_logger(__name__)


class QueryExpander:
    """Expand queries into multiple variations for broader retrieval."""

    def __init__(self, llm: LLMProvider, num_queries: int = 3) -> None:
        self.llm = llm
        self.num_queries = num_queries

    def expand(self, query: str, **kwargs: Any) -> list[str]:
        """Generate multiple query variations."""
        try:
            prompt = MULTI_QUERY_PROMPT.format(query=query, num_queries=self.num_queries)
            response = self.llm.generate(prompt, **kwargs)
            queries = [
                q.strip().lstrip("0123456789.- ")
                for q in response.split("\n")
                if q.strip()
            ]
            expanded = [query] + queries[: self.num_queries]
            logger.info(
                "query_expanded",
                original=query,
                num_variants=len(expanded),
            )
            return expanded
        except Exception as e:
            logger.warning("query_expansion_failed", error=str(e))
            return [query]
