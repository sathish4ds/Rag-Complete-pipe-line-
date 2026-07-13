from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    top_k: int = Field(5, ge=1, le=100)
    retrieval_strategy: str = Field("dense")
    rerank: bool = Field(False)
    rerank_model: str = Field("cross-encoder/ms-marco-MiniLM-L-6-v2")
    filter: dict[str, Any] | None = None
    stream: bool = Field(False)
    llm_model: str = Field("gpt-4o-mini")


class QueryResponse(BaseModel):
    answer: str = ""
    documents: list[dict[str, Any]] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    strategy: str = ""
    latency_ms: float = 0.0
    token_count: int = 0
    error: str | None = None
