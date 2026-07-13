from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class DOCXLoader(DocumentLoader):
    """DOCX document loader using python-docx."""

    supported_extensions = {".docx", ".doc"}

    def __init__(self, extract_tables: bool = True, extract_images: bool = False) -> None:
        self.extract_tables = extract_tables
        self.extract_images = extract_images

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        return self._load_docx(filepath, **kwargs)

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "DOCXLoader"
        return documents

    def _load_docx(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        from docx import Document as DocxDocument

        doc = DocxDocument(str(filepath))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs)

        metadata: dict[str, Any] = {
            "source": str(filepath),
            "paragraph_count": len(paragraphs),
        }

        if self.extract_tables:
            tables_data: list[list[str]] = []
            for table in doc.tables:
                for row in table.rows:
                    tables_data.append([cell.text.strip() for cell in row.cells])
            if tables_data:
                metadata["tables"] = tables_data

        return [Document(page_content=text, metadata=metadata)]
