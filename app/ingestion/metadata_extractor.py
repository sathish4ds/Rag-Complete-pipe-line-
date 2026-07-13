from __future__ import annotations

from pathlib import Path
from typing import Any


class MetadataExtractor:
    """Extract rich metadata from documents."""

    @staticmethod
    def from_pdf(filepath: str | Path) -> dict[str, Any]:
        """Extract PDF metadata including author, title, subject, etc."""
        try:
            import fitz

            doc = fitz.open(str(filepath))
            meta = doc.metadata or {}
            doc.close()
            return {
                "title": meta.get("title", ""),
                "author": meta.get("author", ""),
                "subject": meta.get("subject", ""),
                "keywords": meta.get("keywords", ""),
                "producer": meta.get("producer", ""),
                "creator": meta.get("creator", ""),
                "format": "PDF",
            }
        except Exception:
            return {"format": "PDF"}

    @staticmethod
    def from_docx(filepath: str | Path) -> dict[str, Any]:
        """Extract DOCX metadata."""
        try:
            from docx import Document as DocxDocument

            doc = DocxDocument(str(filepath))
            props = doc.core_properties
            return {
                "title": props.title or "",
                "author": props.author or "",
                "subject": props.subject or "",
                "keywords": props.keywords or "",
                "created": str(props.created) if props.created else "",
                "modified": str(props.modified) if props.modified else "",
                "format": "DOCX",
            }
        except Exception:
            return {"format": "DOCX"}

    @staticmethod
    def from_image(filepath: str | Path) -> dict[str, Any]:
        """Extract image metadata."""
        try:
            from PIL import Image

            with Image.open(str(filepath)) as img:
                return {
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    "format": img.format or "",
                    "dpi": img.info.get("dpi", (72, 72)),
                }
        except Exception:
            return {"format": "IMAGE"}

    @staticmethod
    def extract_common(filepath: str | Path) -> dict[str, Any]:
        """Extract common file metadata."""
        path = Path(filepath)
        stat = path.stat()
        return {
            "filename": path.name,
            "extension": path.suffix.lower(),
            "file_size_bytes": stat.st_size,
            "created_timestamp": stat.st_ctime,
            "modified_timestamp": stat.st_mtime,
            "absolute_path": str(path.absolute()),
        }
