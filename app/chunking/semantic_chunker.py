from __future__ import annotations

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker as LangChainSemanticChunker

from app.chunking.base import Chunker


class SemanticChunker(Chunker):
    """Semantic chunking using embedding similarity to detect topic boundaries."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        embeddings_model: str = "all-MiniLM-L6-v2",
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float = 0.95,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.breakpoint_threshold_type = breakpoint_threshold_type
        self.breakpoint_threshold_amount = breakpoint_threshold_amount

        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
            self._splitter = LangChainSemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type=breakpoint_threshold_type,
                breakpoint_threshold_amount=breakpoint_threshold_amount,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except ImportError:
            raise ImportError("sentence-transformers required for SemanticChunker")

    def chunk(self, documents: list[Document]) -> list[Document]:
        chunks = self._splitter.split_documents(documents)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_strategy"] = "semantic"
        return chunks
