from __future__ import annotations

from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class HTMLLoader(DocumentLoader):
    """HTML document loader using BeautifulSoup."""

    supported_extensions = {".html", ".htm"}

    def __init__(self, extract_links: bool = False, strip_tags: bool = True) -> None:
        self.extract_links = extract_links
        self.strip_tags = strip_tags

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        with open(filepath, encoding="utf-8", errors="replace") as f:
            html_content = f.read()
        return self._parse_html(html_content, filepath)

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "HTMLLoader"
        return documents

    def _parse_html(self, html_content: str, filepath: str | Path) -> list[Document]:
        soup = BeautifulSoup(html_content, "html.parser")

        title = soup.title.string.strip() if soup.title and soup.title.string else ""

        body = soup.find("body")
        text = body.get_text(separator="\n", strip=True) if body else soup.get_text(separator="\n", strip=True)

        metadata: dict[str, Any] = {
            "source": str(filepath),
            "title": title,
        }

        if self.extract_links:
            links = [
                {"text": a.get_text(strip=True), "href": a.get("href", "")}
                for a in soup.find_all("a", href=True)
            ]
            if links:
                metadata["links"] = links

        return [Document(page_content=text, metadata=metadata)]
