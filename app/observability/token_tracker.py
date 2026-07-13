from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class TokenTracker:
    """Track token usage across LLM calls."""

    def __init__(self) -> None:
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_calls = 0

    def record(self, prompt_tokens: int = 0, completion_tokens: int = 0, **kwargs: Any) -> None:
        self._total_prompt_tokens += prompt_tokens
        self._total_completion_tokens += completion_tokens
        self._total_calls += 1

    @property
    def total_tokens(self) -> int:
        return self._total_prompt_tokens + self._total_completion_tokens

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "total_calls": self._total_calls,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_tokens_per_call": self.total_tokens / max(self._total_calls, 1),
        }

    def reset(self) -> None:
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_calls = 0
