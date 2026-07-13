from __future__ import annotations


class RAGError(Exception):
    """Base exception for all RAG system errors."""

    def __init__(self, message: str = "", details: dict | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class IngestionError(RAGError):
    """Raised when document ingestion fails."""


class UnsupportedFormatError(IngestionError):
    """Raised when document format is not supported."""


class OCRProcessingError(IngestionError):
    """Raised when OCR processing fails."""


class ChunkingError(RAGError):
    """Raised when chunking fails."""


class EmbeddingError(RAGError):
    """Raised when embedding generation fails."""


class VectorDBError(RAGError):
    """Raised when vector database operation fails."""


class CollectionNotFoundError(VectorDBError):
    """Raised when collection does not exist."""


class RetrievalError(RAGError):
    """Raised when retrieval fails."""


class RerankingError(RAGError):
    """Raised when reranking fails."""


class LLMError(RAGError):
    """Raised when LLM call fails."""


class LLMProviderError(LLMError):
    """Raised when a specific LLM provider errors."""


class FallbackExhaustedError(LLMError):
    """Raised when all fallback providers fail."""


class EvaluationError(RAGError):
    """Raised when evaluation fails."""


class ConfigurationError(RAGError):
    """Raised when configuration is invalid."""


class APIRateLimitError(RAGError):
    """Raised when API rate limit is exceeded."""


class ContextWindowExceededError(LLMError):
    """Raised when context window is exceeded."""
