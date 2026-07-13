from __future__ import annotations

import time

from fastapi import APIRouter

from app.api.schemas.health import HealthResponse
from app.config.settings import settings

router = APIRouter(tags=["health"])

_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        version="0.1.0",
        vector_db=settings.vector_db_type,
        num_documents=0,
        uptime_seconds=round(time.time() - _start_time, 2),
    )
