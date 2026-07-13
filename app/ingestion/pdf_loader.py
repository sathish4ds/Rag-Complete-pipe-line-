from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
import pdfplumber
from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class PDFLoader(DocumentLoader):
    """PDF document loader supporting multiple backends."""

    supported_extensions = {".pdf"}

    def __init__(
        self,
        strategy: str = "pymupdf",
        extract_tables: bool = True,
        extract_images: bool = False,
        ocr_fallback: bool = True,
    ) -> None:
        self.strategy = strategy
        self.extract_tables = extract_tables
        self.extract_images = extract_images
        self.ocr_fallback = ocr_fallback

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        if self.strategy == "pdfplumber":
            return self._load_with_pdfplumber(filepath, **kwargs)
        return self._load_with_pymupdf(filepath, **kwargs)

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = f"PDFLoader({self.strategy})"
        return documents

    def _load_with_pymupdf(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents: list[Document] = []
        doc = fitz.open(str(filepath))
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            if not text.strip() and self.ocr_fallback:
                text = self._ocr_page(page)
            metadata = {
                "page": page_num,
                "total_pages": len(doc),
                "source": str(filepath),
            }
            if self.extract_tables:
                tables = self._extract_tables_from_page(page)
                if tables:
                    metadata["tables"] = tables
            documents.append(Document(page_content=text, metadata=metadata))
        doc.close()
        return documents

    def _load_with_pdfplumber(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents: list[Document] = []
        with pdfplumber.open(str(filepath)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                metadata = {
                    "page": page_num,
                    "total_pages": len(pdf.pages),
                    "source": str(filepath),
                }
                if self.extract_tables:
                    tables = page.extract_tables()
                    if tables:
                        metadata["tables"] = [
                            [str(c) if c else "" for c in row] for table in tables for row in table
                        ]
                documents.append(Document(page_content=text, metadata=metadata))
        return documents

    def _ocr_page(self, page: fitz.Page) -> str:
        try:
            import pytesseract
            from PIL import Image
            import io

            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            return pytesseract.image_to_string(img)
        except ImportError:
            return "[OCR unavailable: pytesseract not installed]"

    def _extract_tables_from_page(self, page: fitz.Page) -> list[list[str]]:
        tables: list[list[str]] = []
        try:
            tab = page.find_tables()
            for table in tab.tables:
                for row in table.extract():
                    tables.append([str(c) if c else "" for c in row])
        except Exception:
            pass
        return tables
