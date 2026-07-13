from __future__ import annotations

from pathlib import Path
from typing import Any

from app.utils.exceptions import OCRProcessingError


class OCRProcessor:
    """OCR processor using Tesseract for image-based text extraction."""

    def __init__(
        self,
        tesseract_cmd: str = "tesseract",
        lang: str = "eng",
        dpi: int = 300,
        psm: int = 3,
    ) -> None:
        self.tesseract_cmd = tesseract_cmd
        self.lang = lang
        self.dpi = dpi
        self.psm = psm

    def process_image(self, image_path: str | Path) -> str:
        """Extract text from a single image file."""
        try:
            import pytesseract
            from PIL import Image

            if self.tesseract_cmd != "tesseract":
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

            img = Image.open(str(image_path))
            config = f"--psm {self.psm} --oem 3"
            text = pytesseract.image_to_string(img, lang=self.lang, config=config)
            return text.strip()
        except ImportError:
            raise OCRProcessingError("pytesseract or Pillow not installed")
        except Exception as e:
            raise OCRProcessingError(f"OCR failed: {e}")

    def process_pil_image(self, image: Any) -> str:
        """Extract text from a PIL Image object."""
        try:
            import pytesseract

            if self.tesseract_cmd != "tesseract":
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

            config = f"--psm {self.psm} --oem 3"
            text = pytesseract.image_to_string(image, lang=self.lang, config=config)
            return text.strip()
        except ImportError:
            raise OCRProcessingError("pytesseract or Pillow not installed")
        except Exception as e:
            raise OCRProcessingError(f"OCR failed: {e}")

    def process_pdf_page(self, page: Any) -> str:
        """Extract text from a PyMuPDF page using OCR."""
        try:
            import pytesseract
            from PIL import Image
            import io

            pix = page.get_pixmap(dpi=self.dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            return self.process_pil_image(img)
        except ImportError:
            raise OCRProcessingError("Required packages not installed")
        except Exception as e:
            raise OCRProcessingError(f"Page OCR failed: {e}")
