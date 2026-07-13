from __future__ import annotations

from typing import Any

import structlog
from datasets import Dataset

from app.evaluation.base import EvaluationMetric, EvaluationResult, Evaluator
from app.utils.exceptions import EvaluationError

logger = structlog.get_logger(__name__)


class RAGASEvaluator(Evaluator):
    """Evaluation using RAGAS metrics."""

    def __init__(
        self,
        metrics: list[str] | None = None,
        llm: Any = None,
        embeddings: Any = None,
    ) -> None:
        self.metrics = metrics or [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ]
        self.llm = llm
        self.embeddings = embeddings

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        **kwargs: Any,
    ) -> EvaluationResult:
        return self.evaluate_batch(
            [question], [answer], [contexts], **kwargs
        )[0]

    def evaluate_batch(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        **kwargs: Any,
    ) -> list[EvaluationResult]:
        try:
            from ragas import evaluate
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            metric_map = {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
            }

            data = {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
            }
            dataset = Dataset.from_dict(data)

            selected_metrics = [
                metric_map[m] for m in self.metrics if m in metric_map
            ]

            kwargs_eval = {}
            if self.llm:
                kwargs_eval["llm"] = self.llm
            if self.embeddings:
                kwargs_eval["embeddings"] = self.embeddings

            result = evaluate(
                dataset=dataset,
                metrics=selected_metrics,
                **kwargs_eval,
            )

            results_list: list[EvaluationResult] = []
            for i in range(len(questions)):
                metrics_list = []
                for metric_name in self.metrics:
                    score_key = metric_name
                    if score_key in result:
                        score = result[score_key][i] if isinstance(result[score_key], list) else float(result[score_key])
                        metrics_list.append(
                            EvaluationMetric(
                                name=metric_name,
                                score=float(score),
                            )
                        )

                avg = sum(m.score for m in metrics_list) / len(metrics_list) if metrics_list else 0.0
                results_list.append(
                    EvaluationResult(
                        metrics=metrics_list,
                        total_score=avg,
                    )
                )

            return results_list

        except ImportError:
            raise EvaluationError("ragas package not installed")
        except Exception as e:
            raise EvaluationError(f"RAGAS evaluation failed: {e}")
