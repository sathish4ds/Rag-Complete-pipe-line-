from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class XLSXLoader(DocumentLoader):
    """Excel document loader using openpyxl/pandas."""

    supported_extensions = {".xlsx", ".xls"}

    def __init__(self, sheet_name: str | None = None, include_headers: bool = True) -> None:
        self.sheet_name = sheet_name
        self.include_headers = include_headers

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        sheet = kwargs.get("sheet_name", self.sheet_name)
        dfs = (
            [pd.read_excel(filepath, sheet_name=sheet)]
            if sheet
            else pd.read_excel(filepath, sheet_name=None).values()
        )
        documents: list[Document] = []
        for df in dfs:
            text_parts: list[str] = []
            if self.include_headers:
                text_parts.append(" | ".join(str(c) for c in df.columns))
            for _, row in df.iterrows():
                text_parts.append(" | ".join(str(v) for v in row))
            text = "\n".join(text_parts)
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(filepath),
                        "rows": len(df),
                        "columns": list(df.columns),
                    },
                )
            )
        return documents

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "XLSXLoader"
        return documents
