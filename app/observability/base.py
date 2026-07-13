from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Tracker(ABC):
    """Abstract base class for observability trackers."""

    @abstractmethod
    def log_retrieval(self, query: str, num_docs: int, latency_ms: float, **kwargs: Any) -> None:
        ...

    @abstractmethod
    def log_generation(self, prompt: str, response: str, latency_ms: float, token_count: int, **kwargs: Any) -> None:
        ...

    @abstractmethod
    def log_evaluation(self, metrics: dict[str, float], **kwargs: Any) -> None:
        ...

    @abstractmethod
    def log_error(self, error_type: str, error_msg: str, **kwargs: Any) -> None:
        ...

    @abstractmethod
    def start_trace(self, name: str, **kwargs: Any) -> Any:
        ...

    @abstractmethod
    def end_trace(self, trace_id: Any, **kwargs: Any) -> None:
        ...
