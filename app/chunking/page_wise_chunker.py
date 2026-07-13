from __future__ import annotations

from langchain_core.documents import Document

from app.chunking.base import Chunker


class PageWiseChunker(Chunker):
    """Chunk by page boundaries, preserving page integrity."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        merge_pages: bool = False,
        max_pages_per_chunk: int = 3,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.merge_pages = merge_pages
        self.max_pages_per_chunk = max_pages_per_chunk

    def chunk(self, documents: list[Document]) -> list[Document]:
        if self.merge_pages:
            return self._chunk_merged_pages(documents)
        return self._chunk_by_page(documents)

    def _chunk_by_page(self, documents: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        for doc in documents:
            if "page" in doc.metadata:
                chunks.append(doc)
            else:
                chunks.append(doc)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_strategy"] = "page_wise"
        return chunks

    def _chunk_merged_pages(self, documents: list[Document]) -> list[Document]:
        pages_by_source: dict[str, list[Document]] = {}
        for doc in documents:
            src = doc.metadata.get("source", "unknown")
            pages_by_source.setdefault(src, []).append(doc)

        chunks: list[Document] = []
        for source, pages in pages_by_source.items():
            pages.sort(key=lambda d: d.metadata.get("page", 0))
            for i in range(0, len(pages), self.max_pages_per_chunk):
                merged_pages = pages[i : i + self.max_pages_per_chunk]
                merged_text = "\n\n".join(d.page_content for d in merged_pages)
                merged_metadata = dict(merged_pages[0].metadata)
                merged_metadata["pages"] = [
                    d.metadata.get("page", 0) for d in merged_pages
                ]
                merged_metadata["chunk_strategy"] = "page_wise"
                chunks.append(Document(page_content=merged_text, metadata=merged_metadata))

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        return chunks
