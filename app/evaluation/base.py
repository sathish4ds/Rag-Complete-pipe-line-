from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class EvaluationMetric(BaseModel):
    name: str
    score: float
    explanation: str = ""


class EvaluationResult(BaseModel):
    metrics: list[EvaluationMetric]
    total_score: float = 0.0
    num_hallucinations: int = 0
    is_pass: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": [m.model_dump() for m in self.metrics],
            "total_score": self.total_score,
            "num_hallucinations": self.num_hallucinations,
            "is_pass": self.is_pass,
        }


class Evaluator(ABC):
    """Abstract base class for evaluation."""

    @abstractmethod
    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        **kwargs: Any,
    ) -> EvaluationResult:
        """Evaluate a single Q&A pair."""
        ...

    @abstractmethod
    def evaluate_batch(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        **kwargs: Any,
    ) -> list[EvaluationResult]:
        """Evaluate multiple Q&A pairs."""
        ...
