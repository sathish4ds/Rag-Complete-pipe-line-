from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document

from app.ingestion.base import DocumentLoader


class CSVLoader(DocumentLoader):
    """CSV document loader using pandas."""

    supported_extensions = {".csv"}

    def __init__(
        self,
        encoding: str = "utf-8",
        include_headers: bool = True,
        row_based: bool = False,
    ) -> None:
        self.encoding = encoding
        self.include_headers = include_headers
        self.row_based = row_based

    def load(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        self.validate(filepath)
        encoding = kwargs.get("encoding", self.encoding)
        df = pd.read_csv(filepath, encoding=encoding)
        return self._dataframe_to_documents(df, filepath)

    def load_with_metadata(self, filepath: str | Path, **kwargs: Any) -> list[Document]:
        documents = self.load(filepath, **kwargs)
        base_metadata = self.get_metadata(filepath)
        for doc in documents:
            doc.metadata.update(base_metadata)
            doc.metadata["loader"] = "CSVLoader"
        return documents

    def _dataframe_to_documents(self, df: pd.DataFrame, filepath: str | Path) -> list[Document]:
        documents: list[Document] = []
        if self.row_based:
            for idx, row in df.iterrows():
                text = "\n".join(f"{col}: {val}" for col, val in row.items())
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": str(filepath), "row": int(idx)},
                    )
                )
        else:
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
