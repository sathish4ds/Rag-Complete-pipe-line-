from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import structlog

from app.observability.base import Tracker

logger = structlog.get_logger(__name__)


class LangSmithTracker(Tracker):
    """LangSmith observability tracker."""

    def __init__(self, project_name: str = "rag-system") -> None:
        self.project_name = project_name
        self._enabled = bool(os.environ.get("LANGCHAIN_API_KEY")) and bool(
            os.environ.get("LANGCHAIN_TRACING_V2")
        )
        if self._enabled:
            logger.info("langsmith_tracker_enabled", project=project_name)
            try:
                from langsmith import Client
                self._client = Client()
            except ImportError:
                logger.warning("langsmith not installed")
                self._enabled = False
        else:
            logger.info("langsmith_tracker_disabled")

    def log_retrieval(self, query: str, num_docs: int, latency_ms: float, **kwargs: Any) -> None:
        if not self._enabled:
            return
        try:
            run_id = uuid4()
            self._client.create_run(
                id=run_id,
                name="retrieval",
                inputs={"query": query},
                outputs={"num_docs": num_docs, "latency_ms": latency_ms},
                extra={"latency_ms": latency_ms, **kwargs},
                run_type="chain",
            )
            self._client.update_run(run_id, outputs={"num_docs": num_docs})
        except Exception as e:
            logger.debug("langsmith_log_failed", error=str(e))

    def log_generation(self, prompt: str, response: str, latency_ms: float, token_count: int, **kwargs: Any) -> None:
        if not self._enabled:
            return
        try:
            run_id = uuid4()
            self._client.create_run(
                id=run_id,
                name="llm_generation",
                inputs={"prompt": prompt[:500]},
                outputs={"response": response[:500]},
                extra={"latency_ms": latency_ms, "token_count": token_count, **kwargs},
                run_type="llm",
            )
        except Exception as e:
            logger.debug("langsmith_log_failed", error=str(e))

    def log_evaluation(self, metrics: dict[str, float], **kwargs: Any) -> None:
        if not self._enabled:
            return
        try:
            self._client.create_feedback(
                project_id=self.project_name,
                feedback_type="evaluation",
                score=metrics.get("overall_score", 0.0),
                comment=str(metrics),
            )
        except Exception as e:
            logger.debug("langsmith_log_failed", error=str(e))

    def log_error(self, error_type: str, error_msg: str, **kwargs: Any) -> None:
        if not self._enabled:
            return
        try:
            run_id = uuid4()
            self._client.create_run(
                id=run_id,
                name=f"error_{error_type}",
                inputs={"error": error_msg, **kwargs},
                outputs={"status": "failed"},
                run_type="chain",
                error=error_msg,
            )
        except Exception as e:
            logger.debug("langsmith_log_failed", error=str(e))

    def start_trace(self, name: str, **kwargs: Any) -> Any:
        if not self._enabled:
            return None
        run_id = uuid4()
        try:
            self._client.create_run(
                id=run_id,
                name=name,
                inputs=kwargs,
                run_type="chain",
            )
            return run_id
        except Exception:
            return None

    def end_trace(self, trace_id: Any, **kwargs: Any) -> None:
        if not self._enabled or trace_id is None:
            return
        try:
            self._client.update_run(trace_id, outputs=kwargs)
        except Exception:
            pass
