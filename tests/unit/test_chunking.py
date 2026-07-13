from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.chunking import (
    FixedChunker,
    PageWiseChunker,
    RecursiveChunker,
    SectionAwareChunker,
    SemanticChunker,
    SlidingWindowChunker,
    get_chunker,
    list_chunkers,
)
from app.utils.exceptions import ChunkingError


def test_list_chunkers() -> None:
    chunkers = list_chunkers()
    assert "fixed" in chunkers
    assert "recursive" in chunkers
    assert "semantic" in chunkers
    assert "page" in chunkers
    assert "section" in chunkers
    assert "sliding" in chunkers


def test_get_chunker_valid() -> None:
    chunker = get_chunker("fixed", chunk_size=256, chunk_overlap=64)
    assert isinstance(chunker, FixedChunker)


def test_get_chunker_invalid() -> None:
    with pytest.raises(ChunkingError):
        get_chunker("nonexistent")


def test_fixed_chunker(sample_documents: list[Document]) -> None:
    chunker = FixedChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(sample_documents)
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.metadata.get("chunk_strategy") == "fixed"


def test_recursive_chunker(sample_documents: list[Document]) -> None:
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(sample_documents)
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.metadata.get("chunk_strategy") == "recursive"


def test_page_wise_chunker(sample_documents: list[Document]) -> None:
    chunker = PageWiseChunker()
    chunks = chunker.chunk(sample_documents)
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.metadata.get("chunk_strategy") == "page_wise"


def test_section_aware_chunker() -> None:
    doc = Document(
        page_content="# Header 1\n\nContent 1\n\n## Header 2\n\nContent 2",
        metadata={"source": "test.md"},
    )
    chunker = SectionAwareChunker(chunk_size=500)
    chunks = chunker.chunk([doc])
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.metadata.get("chunk_strategy") == "section_aware"


def test_sliding_window_chunker(sample_documents: list[Document]) -> None:
    chunker = SlidingWindowChunker(chunk_size=100, chunk_overlap=50)
    chunks = chunker.chunk(sample_documents)
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.metadata.get("chunk_strategy") == "sliding_window"


def test_chunker_invalid_params() -> None:
    with pytest.raises(ChunkingError):
        FixedChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ChunkingError):
        FixedChunker(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ChunkingError):
        FixedChunker(chunk_size=50, chunk_overlap=100)


def test_chunk_single(sample_documents: list[Document]) -> None:
    chunker = RecursiveChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_single(sample_documents[0])
    assert len(chunks) > 0


def test_get_chunk_stats(sample_documents: list[Document]) -> None:
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    stats = chunker.get_chunk_stats(sample_documents)
    assert stats["total_chunks"] > 0
    assert stats["total_characters"] > 0
    assert stats["avg_chunk_size"] > 0
    assert stats["strategy"] == "RecursiveChunker"
