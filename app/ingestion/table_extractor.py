from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class TableExtractor:
    """Extract tables from documents using unstructured or camelot."""

    def __init__(self, strategy: str = "unstructured") -> None:
        self.strategy = strategy

    def extract_from_pdf(self, filepath: str | Path) -> list[list[list[str]]]:
        """Extract tables from PDF file."""
        if self.strategy == "camelot":
            return self._extract_with_camelot(filepath)
        return self._extract_with_unstructured(filepath)

    def _extract_with_unstructured(self, filepath: str | Path) -> list[list[list[str]]]:
        try:
            from unstructured.partition.pdf import partition_pdf

            elements = partition_pdf(str(filepath), strategy="auto")
            tables: list[list[list[str]]] = []
            for el in elements:
                if el.category == "Table":
                    try:
                        import json
                        table_data = json.loads(el.metadata.text_as_html or "{}")
                        tables.append(table_data)
                    except Exception:
                        tables.append([[el.text]])
            return tables
        except ImportError:
            logger.warning("unstructured not installed")
            return []
        except Exception as e:
            logger.error("table_extraction_failed", error=str(e))
            return []

    def _extract_with_camelot(self, filepath: str | Path) -> list[list[list[str]]]:
        try:
            import camelot

            tables = camelot.read_pdf(str(filepath), pages="all", flavor="lattice")
            return [table.data for table in tables]
        except ImportError:
            logger.warning("camelot not installed, falling back to unstructured")
            return self._extract_with_unstructured(filepath)
        except Exception as e:
            logger.error("camelot_extraction_failed", error=str(e))
            return []

    def extract_from_html(self, html_content: str) -> list[list[list[str]]]:
        """Extract tables from HTML content."""
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html_content, "html.parser")
            tables: list[list[list[str]]] = []
            for table in soup.find_all("table"):
                rows: list[list[str]] = []
                for row in table.find_all("tr"):
                    cells = [cell.get_text(strip=True) for cell in row.find_all(["td", "th"])]
                    if cells:
                        rows.append(cells)
                if rows:
                    tables.append(rows)
            return tables
        except ImportError:
            logger.warning("BeautifulSoup not installed")
            return []
