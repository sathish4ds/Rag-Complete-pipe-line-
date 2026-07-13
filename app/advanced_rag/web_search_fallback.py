from __future__ import annotations

from typing import Any

import structlog

from app.llm.base import LLMProvider
from app.retrieval.base import Retriever

logger = structlog.get_logger(__name__)


class WebSearchFallback:
    """Fallback to web search when vector store retrieval is insufficient."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        web_search_fn: callable,
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.web_search_fn = web_search_fn
        self.top_k = top_k

    def answer(self, question: str, **kwargs: Any) -> dict[str, Any]:
        """Try RAG first, fallback to web search if needed."""
        documents = self.retriever.retrieve(question, top_k=kwargs.get("top_k", self.top_k))

        vector_used = bool(documents)

        has_answer = self._check_has_answer(question, documents)

        if has_answer:
            context = "\n\n".join(d.page_content for d in documents)
            from app.prompts.qa_prompts import QA_PROMPT

            prompt = QA_PROMPT.format(context=context, question=question)
            answer = self.llm.generate(prompt)
            return {
                "answer": answer,
                "source": "vector_store",
                "documents": documents,
            }

        logger.info("vector_store_insufficient, falling back to web search")
        try:
            web_text = self.web_search_fn(question)
            web_context = web_text[:3000] if isinstance(web_text, str) else str(web_text)[:3000]
            from app.prompts.qa_prompts import QA_PROMPT

            prompt = QA_PROMPT.format(context=web_context, question=question)
            answer = self.llm.generate(prompt)
            return {
                "answer": answer,
                "source": "web_search",
                "documents": documents,
                "web_context": web_context,
            }
        except Exception as e:
            logger.error("web_search_fallback_failed", error=str(e))
            return {
                "answer": "Could not find information in documents or web search.",
                "source": "none",
                "error": str(e),
            }

    def _check_has_answer(self, question: str, documents: list[Document]) -> bool:
        if not documents:
            return False

        context_preview = "\n\n".join(d.page_content[:300] for d in documents[:3])
        prompt = (
            f"Does the following context contain enough information to answer "
            f"the question? Answer 'yes' or 'no'.\n\n"
            f"Question: {question}\n\nContext: {context_preview}"
        )
        try:
            response = self.llm.generate(prompt).strip().lower()
            return "yes" in response
        except Exception:
            return True
