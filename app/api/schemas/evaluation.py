from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EvaluateRequest(BaseModel):
    questions: list[str] = Field(..., min_length=1)
    answers: list[str] = Field(..., min_length=1)
    contexts: list[list[str]] = Field(..., min_length=1)
    evaluator_type: str = Field("ragas")


class EvaluateResponse(BaseModel):
    results: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class BenchmarkRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1)
    ground_truth: list[list[str]] = Field(..., min_length=1)
    strategies: list[str] = Field(default_factory=lambda: ["dense", "bm25", "hybrid"])


class BenchmarkResponse(BaseModel):
    results: dict[str, dict[str, float]] = Field(default_factory=dict)
    error: str | None = None
