from __future__ import annotations

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.utils.exceptions import (
    ChunkingError,
    EmbeddingError,
    IngestionError,
    LLMError,
    RAGError,
    RetrievalError,
    VectorDBError,
)

logger = structlog.get_logger(__name__)


def setup_error_handlers(app: FastAPI) -> None:
    """Setup global error handlers."""

    @app.exception_handler(RAGError)
    async def rag_error_handler(request: Request, exc: RAGError) -> JSONResponse:
        logger.error("rag_error", error=exc.message, details=exc.details)
        return JSONResponse(
            status_code=400,
            content={"error": exc.message, "details": exc.details, "type": exc.__class__.__name__},
        )

    @app.exception_handler(IngestionError)
    async def ingestion_error_handler(request: Request, exc: IngestionError) -> JSONResponse:
        logger.error("ingestion_error", error=str(exc))
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "type": "IngestionError"},
        )

    @app.exception_handler(ChunkingError)
    async def chunking_error_handler(request: Request, exc: ChunkingError) -> JSONResponse:
        logger.error("chunking_error", error=str(exc))
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "type": "ChunkingError"},
        )

    @app.exception_handler(EmbeddingError)
    async def embedding_error_handler(request: Request, exc: EmbeddingError) -> JSONResponse:
        logger.error("embedding_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "type": "EmbeddingError"},
        )

    @app.exception_handler(VectorDBError)
    async def vectordb_error_handler(request: Request, exc: VectorDBError) -> JSONResponse:
        logger.error("vectordb_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "type": "VectorDBError"},
        )

    @app.exception_handler(RetrievalError)
    async def retrieval_error_handler(request: Request, exc: RetrievalError) -> JSONResponse:
        logger.error("retrieval_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "type": "RetrievalError"},
        )

    @app.exception_handler(LLMError)
    async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
        logger.error("llm_error", error=str(exc))
        return JSONResponse(
            status_code=502,
            content={"error": str(exc), "type": "LLMError"},
        )

    @app.exception_handler(Exception)
    async def general_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "type": "InternalError"},
        )
