from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document

from app.utils.exceptions import ChunkingError


class Chunker(ABC):
    """Abstract base class for chunking strategies."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128) -> None:
        if chunk_size <= 0:
            raise ChunkingError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ChunkingError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ChunkingError(f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, documents: list[Document]) -> list[Document]:
        """Chunk a list of documents into smaller chunks."""
        ...

    def chunk_single(self, document: Document) -> list[Document]:
        """Chunk a single document."""
        return self.chunk([document])

    def get_chunk_stats(self, documents: list[Document]) -> dict[str, Any]:
        """Get statistics about the chunking result."""
        chunks = self.chunk(documents)
        total_chars = sum(len(d.page_content) for d in chunks)
        return {
            "total_chunks": len(chunks),
            "total_characters": total_chars,
            "avg_chunk_size": total_chars / len(chunks) if chunks else 0,
            "min_chunk_size": min(len(d.page_content) for d in chunks) if chunks else 0,
            "max_chunk_size": max(len(d.page_content) for d in chunks) if chunks else 0,
            "strategy": self.__class__.__name__,
        }
