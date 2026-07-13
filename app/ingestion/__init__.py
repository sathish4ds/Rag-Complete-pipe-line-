from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader
from app.ingestion.csv_loader import CSVLoader
from app.ingestion.docx_loader import DOCXLoader
from app.ingestion.html_loader import HTMLLoader
from app.ingestion.json_loader import JSONLoader
from app.ingestion.md_loader import MarkdownLoader
from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.txt_loader import TXTLoader
from app.ingestion.xlsx_loader import XLSXLoader
from app.utils.exceptions import UnsupportedFormatError
from app.utils.helpers import detect_file_type

_LOADER_REGISTRY: dict[str, type[DocumentLoader]] = {
    "pdf": PDFLoader,
    "docx": DOCXLoader,
    "txt": TXTLoader,
    "csv": CSVLoader,
    "xlsx": XLSXLoader,
    "json": JSONLoader,
    "html": HTMLLoader,
    "markdown": MarkdownLoader,
}


def get_loader(filepath: str | Path, **kwargs: Any) -> DocumentLoader:
    """Factory function to get the appropriate loader for a file."""
    file_type = detect_file_type(filepath)
    loader_cls = _LOADER_REGISTRY.get(file_type)
    if loader_cls is None:
        raise UnsupportedFormatError(f"No loader available for: {file_type}")
    return loader_cls(**kwargs)


def load_document(filepath: str | Path, **kwargs: Any) -> list[Document]:
    """Load a document with automatic format detection."""
    loader = get_loader(filepath, **kwargs)
    return loader.load_with_metadata(filepath, **kwargs)


def load_documents(filepaths: list[str | Path], **kwargs: Any) -> list[Document]:
    """Load multiple documents."""
    documents: list[Document] = []
    for fp in filepaths:
        documents.extend(load_document(fp, **kwargs))
    return documents


__all__ = [
    "DocumentLoader",
    "PDFLoader",
    "DOCXLoader",
    "TXTLoader",
    "CSVLoader",
    "XLSXLoader",
    "JSONLoader",
    "HTMLLoader",
    "MarkdownLoader",
    "get_loader",
    "load_document",
    "load_documents",
]
