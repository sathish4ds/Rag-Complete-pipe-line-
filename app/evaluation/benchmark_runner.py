from __future__ import annotations

import time
from typing import Any

import structlog

from app.evaluation.base import EvaluationResult
from app.evaluation.evaluation_report import EvaluationReport

logger = structlog.get_logger(__name__)


class BenchmarkRunner:
    """Run benchmarks across multiple strategies and collect metrics."""

    def __init__(self) -> None:
        self.results: dict[str, dict[str, Any]] = {}

    def benchmark_retrieval(
        self,
        strategies: dict[str, Any],
        queries: list[str],
        ground_truth: list[list[str]],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Benchmark retrieval strategies."""
        for name, retriever in strategies.items():
            logger.info("benchmarking_retrieval", strategy=name)
            latencies: list[float] = []
            precisions: list[float] = []
            recalls: list[float] = []

            for query, truth in zip(queries, ground_truth):
                start = time.perf_counter()
                docs = retriever.retrieve(query, top_k=top_k)
                elapsed = time.perf_counter() - start

                retrieved_texts = [d.page_content[:200] for d in docs]
                relevant = sum(1 for t in retrieved_texts if any(g in t for g in truth))

                latencies.append(elapsed)
                precisions.append(relevant / max(len(docs), 1))
                recalls.append(relevant / max(len(truth), 1))

            avg_latency = sum(latencies) / len(latencies)
            p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]

            self.results[name] = {
                "avg_latency_ms": round(avg_latency * 1000, 2),
                "p95_latency_ms": round(p95_latency * 1000, 2),
                "avg_precision": round(sum(precisions) / len(precisions), 4),
                "avg_recall": round(sum(recalls) / len(recalls), 4),
                "f1_score": round(
                    2
                    * (sum(precisions) / len(precisions))
                    * (sum(recalls) / len(recalls))
                    / max(
                        (sum(precisions) / len(precisions) + sum(recalls) / len(recalls)),
                        0.001,
                    ),
                    4,
                ),
            }

        return self.results

    def benchmark_evaluation(
        self,
        evaluators: dict[str, Any],
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> dict[str, list[EvaluationResult]]:
        """Benchmark evaluation strategies."""
        results: dict[str, list[EvaluationResult]] = {}
        for name, evaluator in evaluators.items():
            logger.info("benchmarking_evaluation", evaluator=name)
            results[name] = evaluator.evaluate_batch(questions, answers, contexts)
        return results

    def compare_reports(self, eval_results: dict[str, list[EvaluationResult]]) -> dict[str, Any]:
        """Compare evaluation reports across strategies."""
        comparison: dict[str, Any] = {}
        for name, results in eval_results.items():
            report = EvaluationReport(results)
            comparison[name] = report.summary()
        return comparison

    def to_dataframe(self) -> Any:
        """Convert benchmark results to a pandas DataFrame."""
        try:
            import pandas as pd
            return pd.DataFrame(self.results).T
        except ImportError:
            return self.results
