from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from langchain_core.documents import Document

from app.llm.base import LLMProvider
from app.retrieval.base import Retriever

logger = structlog.get_logger(__name__)


class MultiModalRAG:
    """Multi-modal RAG supporting text + image understanding."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        caption_extractor: Any | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.caption_extractor = caption_extractor

    def answer_with_images(
        self,
        question: str,
        image_paths: list[str | Path] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Answer a question with optional image context."""
        text_docs = self.retriever.retrieve(question, top_k=kwargs.get("top_k", 5))
        context_parts = [d.page_content for d in text_docs]

        image_contexts: list[str] = []
        if image_paths and self.caption_extractor:
            for img_path in image_paths:
                caption = self.caption_extractor.extract_caption(img_path)
                if caption:
                    image_contexts.append(f"[Image: {Path(img_path).name}] Caption: {caption}")

        all_context = "\n\n".join(context_parts + image_contexts)

        prompt = (
            f"Answer the question using the provided text context and image descriptions.\n\n"
            f"Context:\n{all_context}\n\nQuestion: {question}\n\nAnswer:"
        )
        answer = self.llm.generate(prompt)

        return {
            "answer": answer,
            "text_documents": text_docs,
            "image_descriptions": image_contexts,
            "strategy": "multi_modal",
        }

    def describe_image(self, image_path: str | Path) -> str:
        """Generate a text description of an image."""
        if self.caption_extractor:
            return self.caption_extractor.extract_caption(image_path)
        return ""
