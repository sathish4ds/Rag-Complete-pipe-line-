from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class ImageCaptionExtractor:
    """Extract captions from images using BLIP or similar models."""

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base") -> None:
        self.model_name = model_name
        self._processor = None
        self._model = None

    def _load_model(self) -> None:
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor

            self._processor = BlipProcessor.from_pretrained(self.model_name)
            self._model = BlipForConditionalGeneration.from_pretrained(self.model_name)
            logger.info("caption_model_loaded", model=self.model_name)
        except ImportError:
            logger.warning("transformers not available, caption extraction disabled")
        except Exception as e:
            logger.error("caption_model_failed", error=str(e))

    def extract_caption(self, image_path: str | Path) -> str:
        """Generate a caption for the given image."""
        try:
            from PIL import Image
        except ImportError:
            logger.warning("Pillow not installed")
            return ""

        if self._model is None:
            self._load_model()
        if self._model is None:
            return ""

        try:
            image = Image.open(str(image_path)).convert("RGB")
            inputs = self._processor(image, return_tensors="pt")
            out = self._model.generate(**inputs)
            caption = self._processor.decode(out[0], skip_special_tokens=True)
            return caption
        except Exception as e:
            logger.error("caption_extraction_failed", error=str(e))
            return ""

    def extract_captions_batch(self, image_paths: list[str | Path]) -> list[dict[str, Any]]:
        """Extract captions for multiple images."""
        results: list[dict[str, Any]] = []
        for path in image_paths:
            caption = self.extract_caption(path)
            results.append({"path": str(path), "caption": caption})
        return results
