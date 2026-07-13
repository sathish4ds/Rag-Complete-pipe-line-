from __future__ import annotations

from pathlib import Path

import pytest

from app.chunking import RecursiveChunker
from app.ingestion import load_document
from app.utils.exceptions import UnsupportedFormatError


def test_load_text_document(test_document_paths: list[Path]) -> None:
    text_path = next(p for p in test_document_paths if p.suffix == ".txt")
    docs = load_document(text_path)
    assert len(docs) > 0
    assert "test document" in docs[0].page_content.lower()
    assert "source" in docs[0].metadata


def test_load_markdown_document(test_document_paths: list[Path]) -> None:
    md_path = next(p for p in test_document_paths if p.suffix == ".md")
    docs = load_document(md_path)
    assert len(docs) > 0
    assert "test document" in docs[0].page_content.lower()


def test_load_json_document(test_document_paths: list[Path]) -> None:
    json_path = next(p for p in test_document_paths if p.suffix == ".json")
    docs = load_document(json_path)
    assert len(docs) > 0


def test_load_invalid_format(temp_dir: Path) -> None:
    invalid_path = temp_dir / "test.xyz"
    invalid_path.write_text("test")
    with pytest.raises(UnsupportedFormatError):
        load_document(invalid_path)


def test_ingest_and_chunk_pipeline(test_document_paths: list[Path]) -> None:
    all_docs = []
    for path in test_document_paths:
        docs = load_document(path)
        all_docs.extend(docs)
    assert len(all_docs) >= 3

    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(all_docs)
    assert len(chunks) > 0
    for chunk in chunks:
        assert len(chunk.page_content) > 0
        assert "chunk_strategy" in chunk.metadata


def test_ingestion_metadata(test_document_paths: list[Path]) -> None:
    for path in test_document_paths:
        docs = load_document(path)
        for doc in docs:
            assert "source" in doc.metadata
            assert "filename" in doc.metadata
            assert "filetype" in doc.metadata or "loader" in doc.metadata
