from __future__ import annotations

import structlog
from fastapi import APIRouter

from app.api.schemas.evaluation import (
    BenchmarkRequest,
    BenchmarkResponse,
    EvaluateRequest,
    EvaluateResponse,
)
from app.evaluation import BenchmarkRunner, EvaluationReport, RAGASEvaluator
from app.retrieval import get_retriever
from app.utils.exceptions import EvaluationError

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/evaluate", tags=["evaluation"])


@router.post("", response_model=EvaluateResponse)
async def evaluate(request: EvaluateRequest) -> EvaluateResponse:
    """Evaluate RAG outputs."""
    try:
        if request.evaluator_type == "ragas":
            evaluator = RAGASEvaluator()
        else:
            from app.evaluation import DeepEvalEvaluator
            evaluator = DeepEvalEvaluator()

        results = evaluator.evaluate_batch(
            request.questions, request.answers, request.contexts
        )
        report = EvaluationReport(results)

        return EvaluateResponse(
            results=[r.to_dict() for r in results],
            summary=report.summary(),
        )
    except EvaluationError as e:
        return EvaluateResponse(error=str(e))
    except Exception as e:
        return EvaluateResponse(error=f"Evaluation failed: {e}")


@router.post("/benchmark", response_model=BenchmarkResponse)
async def benchmark(request: BenchmarkRequest) -> BenchmarkResponse:
    """Benchmark retrieval strategies."""
    try:
        runner = BenchmarkRunner()
        strategies = {}
        for strategy_name in request.strategies:
            retriever = get_retriever(strategy_name)
            strategies[strategy_name] = retriever

        results = runner.benchmark_retrieval(
            strategies, request.queries, request.ground_truth
        )
        return BenchmarkResponse(results=results)
    except Exception as e:
        return BenchmarkResponse(error=str(e))
