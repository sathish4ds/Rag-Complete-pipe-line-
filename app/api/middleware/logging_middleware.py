from __future__ import annotations

import time
from typing import Any

import structlog
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = structlog.get_logger(__name__)


class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for logging requests and responses."""

    async def dispatch(self, request: Request, call_next: callable) -> Response:
        start = time.perf_counter()
        body = await request.body()

        response = await call_next(request)

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "api_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=round(elapsed, 2),
            content_length=len(body),
        )

        return response


def setup_middleware(app: FastAPI) -> None:
    """Setup middleware for the FastAPI app."""
    app.add_middleware(LoggingMiddleware)
