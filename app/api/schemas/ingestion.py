from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    file_paths: list[str] = Field(..., description="Paths to files to ingest")
    chunk_strategy: str = Field("recursive", description="Chunking strategy")
    chunk_size: int = Field(512, ge=64, le=4096)
    chunk_overlap: int = Field(128, ge=0, le=1024)
    embedding_model: str = Field("text-embedding-3-large")
    vector_db_type: str = Field("chroma")


class IngestResponse(BaseModel):
    status: str = "success"
    num_documents: int = 0
    num_chunks: int = 0
    collection_name: str = ""
    errors: list[str] = []


class DeleteRequest(BaseModel):
    ids: list[str] = Field(default_factory=list)
    collection_name: str = "rag_docs"
