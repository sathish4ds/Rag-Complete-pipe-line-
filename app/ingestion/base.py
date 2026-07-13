from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.utils.exceptions import UnsupportedFormatError


class DocumentLoader(ABC):
    """Abstract base class for all document loaders."""

    supported_extensions: set[str] = set()

    @abstractmethod
    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        """Load documents from a file path."""
        ...

    @abstractmethod
    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        """Load documents with enhanced metadata extraction."""
        ...

    def validate(self, filepath: str | Path) -> None:
        """Validate that the file exists and has a supported extension."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        ext = path.suffix.lower()
        if self.supported_extensions and ext not in self.supported_extensions:
            raise UnsupportedFormatError(
                f"Unsupported format: {ext}. Supported: {self.supported_extensions}"
            )

    def get_metadata(self, filepath: str | Path) -> dict[str, Any]:
        """Extract basic file metadata."""
        path = Path(filepath)
        stat = path.stat()
        return {
            "source": str(path.absolute()),
            "filename": path.name,
            "filetype": path.suffix.lower().lstrip("."),
            "file_size": stat.st_size,
            "created": stat.st_ctime,
            "modified": stat.st_mtime,
            "extension": path.suffix.lower(),
        }
