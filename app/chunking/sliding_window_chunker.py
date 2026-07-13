from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking.base import Chunker


class SlidingWindowChunker(Chunker):
    """Sliding window chunking with overlapping windows."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        window_step: int | None = None,
        separators: list[str] | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.window_step = window_step or (chunk_size - chunk_overlap)
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            length_function=len,
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        all_chunks = self._splitter.split_documents(documents)
        windowed_chunks: list[Document] = []
        step = self.window_step

        for i in range(0, len(all_chunks), step):
            window = all_chunks[i : i + 2]
            if not window:
                continue

            merged_text = "\n\n".join(d.page_content for d in window)
            metadata = dict(window[0].metadata)
            metadata["chunk_strategy"] = "sliding_window"
            metadata["chunk_index"] = len(windowed_chunks)
            metadata["window_start"] = i
            metadata["window_end"] = i + len(window)
            metadata["is_window"] = True

            windowed_chunks.append(Document(page_content=merged_text, metadata=metadata))

        return windowed_chunks
