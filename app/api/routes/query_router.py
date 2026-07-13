from __future__ import annotations

import time

import structlog
from fastapi import APIRouter

from app.api.schemas.query import QueryRequest, QueryResponse
from app.config.settings import settings
from app.embeddings import get_embedder
from app.llm import get_llm
from app.prompts.qa_prompts import QA_PROMPT
from app.reranking import CrossEncoderReranker, RerankingPipeline
from app.retrieval import DenseRetriever, get_retriever
from app.vectordb import get_vectordb

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Process a RAG query."""
    start = time.perf_counter()

    try:
        embedder = get_embedder("openai")
        vectordb = get_vectordb(
            "chroma",
            collection_name=settings.chroma_collection_name,
            embedding_function=embedder.to_langchain(),
        )
        dense_retriever = DenseRetriever(vector_store=vectordb, top_k=request.top_k * 2)

        if request.rerank:
            reranker = CrossEncoderReranker(model_name=request.rerank_model, top_k=request.top_k)
            pipeline = RerankingPipeline(dense_retriever, reranker, final_k=request.top_k)
            result = pipeline.run(request.query)
            documents = result.documents
            scores = result.scores
        else:
            documents = dense_retriever.retrieve(
                request.query,
                top_k=request.top_k,
                filter=request.filter,
            )
            scores = [1.0] * len(documents)

        context = "\n\n".join(d.page_content for d in documents)
        prompt = QA_PROMPT.format(context=context, question=request.query)

        llm = get_llm("openai", model_name=request.llm_model)
        answer = llm.generate(prompt)

        latency = (time.perf_counter() - start) * 1000

        return QueryResponse(
            answer=answer,
            documents=[
                {
                    "content": d.page_content[:500],
                    "metadata": d.metadata,
                    "score": scores[i] if i < len(scores) else 0.0,
                }
                for i, d in enumerate(documents)
            ],
            scores=scores,
            strategy="reranked" if request.rerank else "dense",
            latency_ms=round(latency, 2),
        )

    except Exception as e:
        logger.error("query_failed", error=str(e))
        return QueryResponse(
            answer=f"Query failed: {e}",
            error=str(e),
        )
