from __future__ import annotations

from typing import Any, Literal

import structlog

from app.llm.base import LLMProvider
from app.retrieval.base import Retriever

logger = structlog.get_logger(__name__)


class AdaptiveRAG:
    """Adaptive RAG: route queries to appropriate strategy based on complexity."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        web_search_fn: callable | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.web_search_fn = web_search_fn

    def classify(self, query: str) -> Literal["simple", "moderate", "complex"]:
        """Classify query complexity."""
        prompt = (
            f"Classify this question as 'simple', 'moderate', or 'complex'. "
            f"Simple: factual, direct. Moderate: requires reasoning. "
            f"Complex: multi-step, analytical.\nQuestion: {query}\nClass:"
        )
        try:
            response = self.llm.generate(prompt).strip().lower()
            if "simple" in response:
                return "simple"
            elif "complex" in response:
                return "complex"
            return "moderate"
        except Exception:
            return "moderate"

    def answer(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Route query to appropriate strategy."""
        complexity = self.classify(query)
        logger.info("adaptive_routing", query=query, complexity=complexity)

        if complexity == "simple":
            return self._handle_simple(query)
        elif complexity == "complex":
            return self._handle_complex(query, **kwargs)
        return self._handle_moderate(query, **kwargs)

    def _handle_simple(self, query: str) -> dict[str, Any]:
        from app.prompts.qa_prompts import QA_PROMPT

        prompt = QA_PROMPT.format(
            context="Answer directly from knowledge.", question=query
        )
        answer = self.llm.generate(prompt)
        return {
            "answer": answer,
            "strategy": "direct",
            "complexity": "simple",
            "documents": [],
        }

    def _handle_moderate(self, query: str, **kwargs: Any) -> dict[str, Any]:
        documents = self.retriever.retrieve(query, top_k=kwargs.get("top_k", 5))
        context = "\n\n".join(d.page_content for d in documents)
        from app.prompts.qa_prompts import QA_PROMPT

        prompt = QA_PROMPT.format(context=context, question=query)
        answer = self.llm.generate(prompt)
        return {
            "answer": answer,
            "strategy": "rag",
            "complexity": "moderate",
            "documents": documents,
        }

    def _handle_complex(self, query: str, **kwargs: Any) -> dict[str, Any]:
        documents = self.retriever.retrieve(query, top_k=kwargs.get("top_k", 10))

        if self.web_search_fn:
            try:
                web_text = self.web_search_fn(query)
                if web_text:
                    from langchain_core.documents import Document
                    documents.append(
                        Document(page_content=web_text, metadata={"source": "web"})
                    )
            except Exception as e:
                logger.warning("web_search_failed", error=str(e))

        context = "\n\n".join(d.page_content[:500] for d in documents[:5])

        prompt = (
            f"You are a research assistant. Answer the following complex question "
            f"step by step using the provided context.\n\n"
            f"Context: {context}\n\nQuestion: {query}\n\n"
            f"Think step by step, then provide a final answer."
        )
        answer = self.llm.generate(prompt)
        return {
            "answer": answer,
            "strategy": "agentic_rag",
            "complexity": "complex",
            "documents": documents,
        }
