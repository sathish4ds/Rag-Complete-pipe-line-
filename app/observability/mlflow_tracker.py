from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import structlog

from app.observability.base import Tracker

logger = structlog.get_logger(__name__)


class MLflowTracker(Tracker):
    """MLflow observability tracker."""

    def __init__(self, tracking_uri: str = "./mlruns", experiment_name: str = "rag-system") -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self._active_run = None
        try:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            self._mlflow = mlflow
            self._enabled = True
            logger.info("mlflow_tracker_enabled")
        except ImportError:
            logger.warning("mlflow not installed")
            self._enabled = False

    def _log_params(self, **kwargs: Any) -> None:
        if self._enabled and self._mlflow.active_run():
            for k, v in kwargs.items():
                try:
                    self._mlflow.log_param(k, v)
                except Exception:
                    pass

    def _log_metrics(self, **kwargs: Any) -> None:
        if self._enabled and self._mlflow.active_run():
            for k, v in kwargs.items():
                try:
                    self._mlflow.log_metric(k, v)
                except Exception:
                    pass

    def log_retrieval(self, query: str, num_docs: int, latency_ms: float, **kwargs: Any) -> None:
        self._log_metrics(**{"retrieval_latency_ms": latency_ms, "retrieval_num_docs": num_docs})

    def log_generation(self, prompt: str, response: str, latency_ms: float, token_count: int, **kwargs: Any) -> None:
        self._log_metrics(**{
            "generation_latency_ms": latency_ms,
            "token_count": token_count,
        })

    def log_evaluation(self, metrics: dict[str, float], **kwargs: Any) -> None:
        self._log_metrics(**metrics)

    def log_error(self, error_type: str, error_msg: str, **kwargs: Any) -> None:
        self._log_metrics(**{"error_count": 1})
        if self._enabled and self._mlflow.active_run():
            self._mlflow.set_tag("last_error", f"{error_type}: {error_msg[:200]}")

    def start_trace(self, name: str, **kwargs: Any) -> Any:
        if not self._enabled:
            return None
        try:
            self._active_run = self._mlflow.start_run(run_name=name)
            self._log_params(**kwargs)
            return self._active_run.info.run_id
        except Exception as e:
            logger.debug("mlflow_start_run_failed", error=str(e))
            return None

    def end_trace(self, trace_id: Any, **kwargs: Any) -> None:
        if not self._enabled:
            return
        try:
            if kwargs:
                self._log_metrics(**kwargs)
            self._mlflow.end_run()
        except Exception:
            pass
