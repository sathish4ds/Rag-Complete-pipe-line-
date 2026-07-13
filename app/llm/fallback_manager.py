from __future__ import annotations

from typing import Any

import structlog

from app.llm.base import LLMProvider
from app.utils.exceptions import FallbackExhaustedError, LLMError

logger = structlog.get_logger(__name__)


class FallbackManager:
    """Manages fallback between LLM providers."""

    def __init__(self, providers: list[tuple[str, LLMProvider]]) -> None:
        self.providers = providers

    def generate(self, prompt: str, **kwargs: Any) -> str:
        errors: list[str] = []
        for name, provider in self.providers:
            try:
                logger.info("fallback_attempt", provider=name)
                return provider.generate(prompt, **kwargs)
            except LLMError as e:
                logger.warning("fallback_failed", provider=name, error=str(e))
                errors.append(f"{name}: {e}")
        raise FallbackExhaustedError(
            f"All providers failed: {'; '.join(errors)}"
        )

    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        errors: list[str] = []
        for name, provider in self.providers:
            try:
                logger.info("fallback_attempt", provider=name)
                return await provider.agenerate(prompt, **kwargs)
            except LLMError as e:
                logger.warning("fallback_failed", provider=name, error=str(e))
                errors.append(f"{name}: {e}")
        raise FallbackExhaustedError(
            f"All providers failed: {'; '.join(errors)}"
        )

    def generate_structured(self, prompt: str, output_schema: type, **kwargs: Any) -> Any:
        errors: list[str] = []
        for name, provider in self.providers:
            try:
                logger.info("fallback_attempt", provider=name)
                return provider.generate_structured(prompt, output_schema, **kwargs)
            except LLMError as e:
                logger.warning("fallback_failed", provider=name, error=str(e))
                errors.append(f"{name}: {e}")
        raise FallbackExhaustedError(
            f"All providers failed: {'; '.join(errors)}"
        )
