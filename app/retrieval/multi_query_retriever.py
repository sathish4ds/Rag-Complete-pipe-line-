from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from app.retrieval.base import Retriever


class MultiQueryRetriever(Retriever):
    """Multi-query retrieval: generates query variations and merges results."""

    def __init__(
        self,
        base_retriever: Retriever,
        llm: Any,
        top_k: int = 5,
        num_queries: int = 3,
    ) -> None:
        super().__init__(top_k)
        self.base_retriever = base_retriever
        self.llm = llm
        self.num_queries = num_queries

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)
        queries = self._generate_queries(query)
        all_docs: dict[str, Document] = {}

        for q in [query] + queries:
            docs = self.base_retriever.retrieve(q, top_k=k)
            for doc in docs:
                doc_id = doc.metadata.get("chunk_index", id(doc))
                if doc_id not in all_docs:
                    all_docs[doc_id] = doc

        return list(all_docs.values())[:k]

    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)
        queries = self._generate_queries(query)
        all_docs: dict[str, tuple[Document, float]] = {}

        for q in [query] + queries:
            docs = self.base_retriever.retrieve_with_scores(q, top_k=k)
            for doc, score in docs:
                doc_id = doc.metadata.get("chunk_index", id(doc))
                if doc_id not in all_docs or score > all_docs[doc_id][1]:
                    all_docs[doc_id] = (doc, score)

        results = sorted(all_docs.values(), key=lambda x: x[1], reverse=True)
        return results[:k]

    def _generate_queries(self, query: str) -> list[str]:
        try:
            prompt = (
                f"Generate {self.num_queries} different versions of the following query "
                f"to improve search retrieval. Return each on a new line:\nQuery: {query}"
            )
            response = self.llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            queries = [
                q.strip()
                for q in content.split("\n")
                if q.strip() and not q.strip().startswith(("1.", "2.", "3.", "-"))
            ]
            return queries[: self.num_queries]
        except Exception:
            return []
