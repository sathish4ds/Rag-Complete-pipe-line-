from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document

from app.llm.base import LLMProvider
from app.prompts.self_rag_prompts import (
    SELF_RAG_CHECK_PROMPT,
    SELF_RAG_CRITIQUE_PROMPT,
    SELF_RAG_GENERATE_PROMPT,
)
from app.retrieval.base import Retriever

logger = structlog.get_logger(__name__)


class SelfRAG:
    """Self-RAG: retrieve, check relevance, generate, critique, regenerate."""

    def __init__(self, retriever: Retriever, llm: LLMProvider, top_k: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def answer(self, question: str, **kwargs: Any) -> dict[str, Any]:
        """Run Self-RAG pipeline."""
        k = kwargs.get("top_k", self.top_k)

        documents = self.retriever.retrieve(question, top_k=k)

        if not documents:
            return {
                "answer": "I could not find relevant information to answer this question.",
                "documents": [],
                "is_supported": False,
            }

        relevant_docs = self._filter_relevant(question, documents)
        if not relevant_docs:
            return {
                "answer": "Retrieved documents were not relevant enough to answer.",
                "documents": documents,
                "is_supported": False,
            }

        answer = self._generate(question, relevant_docs)
        critique = self._critique(question, relevant_docs, answer)

        if critique == "unsupported":
            logger.info("self_rag_regenerating")
            answer = self._generate(question, relevant_docs[:1])
            critique = self._critique(question, relevant_docs[:1], answer)

        return {
            "answer": answer,
            "documents": relevant_docs,
            "critique": critique,
            "is_supported": critique != "unsupported",
        }

    def _filter_relevant(self, question: str, documents: list[Document]) -> list[Document]:
        relevant: list[Document] = []
        for doc in documents:
            prompt = SELF_RAG_CHECK_PROMPT.format(
                question=question, document=doc.page_content[:1000]
            )
            try:
                response = self.llm.generate(prompt).strip().lower()
                if "yes" in response:
                    relevant.append(doc)
            except Exception:
                relevant.append(doc)
        return relevant

    def _generate(self, question: str, documents: list[Document]) -> str:
        context = "\n\n".join(d.page_content for d in documents)
        prompt = SELF_RAG_GENERATE_PROMPT.format(context=context, question=question)
        return self.llm.generate(prompt)

    def _critique(self, question: str, documents: list[Document], answer: str) -> str:
        context = "\n\n".join(d.page_content[:500] for d in documents)
        prompt = SELF_RAG_CRITIQUE_PROMPT.format(
            question=question, context=context, answer=answer
        )
        try:
            return self.llm.generate(prompt).strip().lower()
        except Exception:
            return "unknown"
