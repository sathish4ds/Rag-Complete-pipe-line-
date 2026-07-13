from __future__ import annotations

from typing import Any, AsyncGenerator

import structlog

from app.llm.base import LLMProvider

logger = structlog.get_logger(__name__)


class StreamingHandler:
    """Handle streaming responses from LLM providers."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def stream(self, prompt: str, **kwargs: Any) -> Any:
        """Stream response chunks."""
        return self.provider.stream(prompt, **kwargs)

    async def astream(self, prompt: str, **kwargs: Any) -> AsyncGenerator[str, None]:
        """Async stream response chunks."""
        async for chunk in self.provider.stream(prompt, **kwargs):
            content = chunk.content if hasattr(chunk, "content") else str(chunk)
            yield content

    def stream_with_callback(
        self, prompt: str, on_token: callable, on_complete: callable | None = None, **kwargs: Any
    ) -> str:
        """Stream with callbacks for each token and completion."""
        full_response: list[str] = []
        for chunk in self.stream(prompt, **kwargs):
            content = chunk.content if hasattr(chunk, "content") else str(chunk)
            full_response.append(content)
            on_token(content)

        result = "".join(full_response)
        if on_complete:
            on_complete(result)
        return result
