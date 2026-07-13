from __future__ import annotations

from pathlib import Path
from typing import Any

import markdown
from bs4 import BeautifulSoup
from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class MarkdownLoader(DocumentLoader):
    """Markdown document loader."""

    supported_extensions = {".md", ".markdown"}

    def __init__(self, preserve_structure: bool = True) -> None:
        self.preserve_structure = preserve_structure

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        with open(filepath, encoding="utf-8") as f:
            md_content = f.read()
        return self._parse_markdown(md_content, filepath)

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "MarkdownLoader"
        return documents

    def _parse_markdown(self, md_content: str, filepath: str | Path) -> list[Document]:
        if self.preserve_structure:
            html = markdown.markdown(md_content, extensions=["extra", "toc"])
            soup = BeautifulSoup(html, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
        else:
            text = md_content

        metadata: dict[str, Any] = {"source": str(filepath)}

        sections: list[str] = []
        current_section = ""
        for line in md_content.split("\n"):
            if line.startswith("#"):
                if current_section:
                    sections.append(current_section)
                current_section = line.strip() + "\n"
            else:
                current_section += line + "\n"
        if current_section:
            sections.append(current_section)

        if len(sections) > 1:
            metadata["sections"] = len(sections)

        return [Document(page_content=text, metadata=metadata)]
