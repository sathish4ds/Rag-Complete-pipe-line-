from __future__ import annotations

import structlog
from langchain_community.embeddings import HuggingFaceEmbeddings

from app.embeddings.base import EmbeddingProvider
from app.utils.exceptions import EmbeddingError

logger = structlog.get_logger(__name__)


class HuggingFaceEmbedder(EmbeddingProvider):
    """HuggingFace embedding provider supporting BGE, MiniLM, E5, etc."""

    MODEL_DIMENSIONS = {
        "BAAI/bge-large-en": 1024,
        "BAAI/bge-base-en": 768,
        "BAAI/bge-small-en": 384,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "sentence-transformers/all-mpnet-base-v2": 768,
        "intfloat/e5-large-v2": 1024,
        "intfloat/e5-base-v2": 768,
    }

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en",
        dimension: int | None = None,
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        dim = dimension or self.MODEL_DIMENSIONS.get(model_name, 768)
        super().__init__(model_name, dim)
        self._client = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": normalize_embeddings,
                "batch_size": 32,
            },
        )
        logger.info(
            "huggingface_embedder_initialized",
            model=model_name,
            dimension=dim,
            device=device,
        )

    def embed_text(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as e:
            raise EmbeddingError(f"HuggingFace embedding failed: {e}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._client.embed_documents(texts)
        except Exception as e:
            raise EmbeddingError(f"HuggingFace batch embedding failed: {e}")

    async def aembed_text(self, text: str) -> list[float]:
        try:
            import asyncio
            return await asyncio.get_event_loop().run_in_executor(
                None, self.embed_text, text
            )
        except Exception as e:
            raise EmbeddingError(f"HuggingFace async embedding failed: {e}")

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            import asyncio
            return await asyncio.get_event_loop().run_in_executor(
                None, self.embed_texts, texts
            )
        except Exception as e:
            raise EmbeddingError(f"HuggingFace async batch embedding failed: {e}")
