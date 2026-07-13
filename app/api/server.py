from __future__ import annotations

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.middleware.error_handler import setup_error_handlers
from app.api.middleware.logging_middleware import setup_middleware
from app.api.routes.evaluation_router import router as evaluation_router
from app.api.routes.health_router import router as health_router
from app.api.routes.ingestion_router import router as ingestion_router
from app.api.routes.query_router import router as query_router
from app.config.logging_config import setup_logging

setup_logging()
logger = structlog.get_logger(__name__)

app = FastAPI(
    title="RAG System API",
    description="Enterprise-grade Retrieval-Augmented Generation API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

setup_middleware(app)
setup_error_handlers(app)

app.include_router(health_router)
app.include_router(ingestion_router)
app.include_router(query_router)
app.include_router(evaluation_router)


@app.on_event("startup")
async def startup() -> None:
    logger.info("api_starting", workers=1)


@app.on_event("shutdown")
async def shutdown() -> None:
    logger.info("api_shutting_down")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
