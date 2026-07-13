from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class JSONLoader(DocumentLoader):
    """JSON document loader."""

    supported_extensions = {".json"}

    def __init__(
        self,
        jq_schema: str | None = None,
        content_key: str | None = "text",
        flatten: bool = False,
    ) -> None:
        self.jq_schema = jq_schema
        self.content_key = content_key
        self.flatten = flatten

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        return self._parse_json(data, filepath)

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "JSONLoader"
        return documents

    def _parse_json(self, data: Any, filepath: str | Path) -> list[Document]:
        documents: list[Document] = []
        if isinstance(data, dict):
            if self.content_key and self.content_key in data:
                text = str(data[self.content_key])
                metadata = {k: v for k, v in data.items() if k != self.content_key}
                documents.append(
                    Document(page_content=text, metadata={**metadata, "source": str(filepath)})
                )
            else:
                text = json.dumps(data, indent=2) if self.flatten else str(data)
                documents.append(
                    Document(page_content=text, metadata={"source": str(filepath)})
                )
        elif isinstance(data, list):
            for item in data:
                documents.extend(self._parse_json(item, filepath))
        else:
            documents.append(
                Document(page_content=str(data), metadata={"source": str(filepath)})
            )
        return documents
