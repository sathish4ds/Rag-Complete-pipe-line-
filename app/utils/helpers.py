from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def generate_document_id(content: str, metadata: dict | None = None) -> str:
    """Generate a deterministic document ID from content and metadata."""
    raw = content + json.dumps(metadata or {}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def generate_chunk_id(doc_id: str, index: int) -> str:
    """Generate a chunk ID from document ID and chunk index."""
    return f"{doc_id}_chunk_{index:04d}"


def sanitize_filename(filename: str) -> str:
    """Remove unsafe characters from filenames."""
    return re.sub(r"[^\w\-_. ]", "_", filename)


def detect_file_type(filepath: str | Path) -> str:
    """Detect file type from extension."""
    ext = Path(filepath).suffix.lower()
    type_map = {
        ".pdf": "pdf",
        ".docx": "docx",
        ".doc": "docx",
        ".txt": "txt",
        ".csv": "csv",
        ".xlsx": "xlsx",
        ".xls": "xlsx",
        ".json": "json",
        ".html": "html",
        ".htm": "html",
        ".md": "markdown",
        ".markdown": "markdown",
    }
    return type_map.get(ext, "unknown")


def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text to max_length with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def normalize_score(score: float, min_score: float = 0.0, max_score: float = 1.0) -> float:
    """Normalize a score to [0, 1] range."""
    if max_score == min_score:
        return 0.5
    return (score - min_score) / (max_score - min_score)


def flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten nested dictionaries."""
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def batch_iterate(items: list[Any], batch_size: int = 32):
    """Yield batches of items."""
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars per token)."""
    return len(text) // 4
