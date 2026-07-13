from __future__ import annotations

from typing import Any

import structlog

from app.evaluation.base import EvaluationMetric, EvaluationResult, Evaluator
from app.utils.exceptions import EvaluationError

logger = structlog.get_logger(__name__)


class DeepEvalEvaluator(Evaluator):
    """Evaluation using DeepEval metrics."""

    def __init__(self, metrics: list[str] | None = None) -> None:
        self.metrics = metrics or [
            "faithfulness",
            "answer_relevancy",
            "contextual_precision",
            "contextual_recall",
            "hallucination",
        ]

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
            from deepeval.metrics import (
                AnswerRelevancyMetric,
                ContextualPrecisionMetric,
                ContextualRecallMetric,
                FaithfulnessMetric,
                HallucinationMetric,
            )
            from deepeval.test_case import LLMTestCase

            metric_objects = []
            for m in self.metrics:
                if m == "faithfulness":
                    metric_objects.append(FaithfulnessMetric())
                elif m == "answer_relevancy":
                    metric_objects.append(AnswerRelevancyMetric())
                elif m == "contextual_precision":
                    metric_objects.append(ContextualPrecisionMetric())
                elif m == "contextual_recall":
                    metric_objects.append(ContextualRecallMetric())
                elif m == "hallucination":
                    metric_objects.append(HallucinationMetric())

            results_list: list[EvaluationResult] = []
            for i in range(len(questions)):
                test_case = LLMTestCase(
                    input=questions[i],
                    actual_output=answers[i],
                    retrieval_context=contexts[i],
                )

                metrics_list = []
                for metric in metric_objects:
                    metric.measure(test_case)
                    metrics_list.append(
                        EvaluationMetric(
                            name=metric.__class__.__name__,
                            score=metric.score,
                            explanation=metric.reason or "",
                        )
                    )

                avg = sum(m.score for m in metrics_list) / len(metrics_list) if metrics_list else 0.0
                hallucination_count = sum(
                    1 for m in metrics_list if "hallucination" in m.name.lower() and m.score < 0.5
                )

                results_list.append(
                    EvaluationResult(
                        metrics=metrics_list,
                        total_score=avg,
                        num_hallucinations=hallucination_count,
                        is_pass=avg >= 0.7,
                    )
                )

            return results_list

        except ImportError:
            raise EvaluationError("deepeval package not installed")
        except Exception as e:
            raise EvaluationError(f"DeepEval evaluation failed: {e}")
