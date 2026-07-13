from __future__ import annotations

import asyncio
import functools
import time
from typing import Any, Callable, ParamSpec, TypeVar

import structlog
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.utils.exceptions import APIRateLimitError, LLMError

logger = structlog.get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def timeit(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator to measure and log function execution time."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("timing", function=func.__name__, duration_ms=round(elapsed * 1000, 2))
        return result

    return wrapper


def async_timeit(func: Callable[P, Any]) -> Callable[P, Any]:
    """Decorator to measure and log async function execution time."""

    @functools.wraps(func)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("timing", function=func.__name__, duration_ms=round(elapsed * 1000, 2))
        return result

    return wrapper


def retry_on_failure(
    max_attempts: int = 3,
    min_wait: int = 2,
    max_wait: int = 30,
    exceptions: tuple[type[Exception], ...] = (LLMError, APIRateLimitError),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator for retrying operations with exponential backoff."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        @retry(
            retry=retry_if_exception_type(exceptions),
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
            before_sleep=before_sleep_log(logger, structlog.stdlib.logging.WARNING),
        )
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            return func(*args, **kwargs)

        return wrapper

    return decorator


def log_call(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator to log function entry and exit."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        logger.debug("enter", function=func.__name__)
        try:
            result = func(*args, **kwargs)
            logger.debug("exit", function=func.__name__)
            return result
        except Exception as e:
            logger.error("error", function=func.__name__, error=str(e))
            raise

    return wrapper


class cached:
    """Simple in-memory cache decorator."""

    def __init__(self, ttl: int = 300) -> None:
        self.ttl = ttl
        self._cache: dict[str, tuple[float, Any]] = {}

    def __call__(self, func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = f"{func.__name__}:{args}:{kwargs}"
            if key in self._cache:
                timestamp, value = self._cache[key]
                if time.time() - timestamp < self.ttl:
                    return value  # type: ignore
            result = func(*args, **kwargs)
            self._cache[key] = (time.time(), result)
            return result

        return wrapper
