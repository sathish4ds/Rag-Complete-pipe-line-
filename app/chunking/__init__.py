from __future__ import annotations

from typing import Any

from app.chunking.base import Chunker
from app.chunking.fixed_chunker import FixedChunker
from app.chunking.page_wise_chunker import PageWiseChunker
from app.chunking.recursive_chunker import RecursiveChunker
from app.chunking.section_aware_chunker import SectionAwareChunker
from app.chunking.semantic_chunker import SemanticChunker
from app.chunking.sliding_window_chunker import SlidingWindowChunker
from app.utils.exceptions import ChunkingError

_CHUNKER_REGISTRY: dict[str, type[Chunker]] = {
    "fixed": FixedChunker,
    "recursive": RecursiveChunker,
    "semantic": SemanticChunker,
    "page": PageWiseChunker,
    "section": SectionAwareChunker,
    "sliding": SlidingWindowChunker,
}


def get_chunker(name: str, **kwargs: Any) -> Chunker:
    """Factory function to get a chunker by name."""
    chunker_cls = _CHUNKER_REGISTRY.get(name)
    if chunker_cls is None:
        raise ChunkingError(f"Unknown chunker: {name}. Available: {list(_CHUNKER_REGISTRY.keys())}")
    return chunker_cls(**kwargs)


def list_chunkers() -> list[str]:
    """List available chunker names."""
    return list(_CHUNKER_REGISTRY.keys())


__all__ = [
    "Chunker",
    "FixedChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "PageWiseChunker",
    "SectionAwareChunker",
    "SlidingWindowChunker",
    "get_chunker",
    "list_chunkers",
]
