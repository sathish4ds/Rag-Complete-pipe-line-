from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class TXTLoader(DocumentLoader):
    """Plain text document loader."""

    supported_extensions = {".txt"}

    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        encoding = kwargs.get("encoding", self.encoding)
        with open(filepath, encoding=encoding, errors="replace") as f:
            text = f.read()
        return [Document(page_content=text, metadata={"source": str(filepath)})]

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "TXTLoader"
            doc.metadata["encoding"] = kwargs.get("encoding", self.encoding)
        return documents
