from __future__ import annotations

import re

from langchain_core.documents import Document

from app.chunking.base import Chunker


class SectionAwareChunker(Chunker):
    """Chunk by document sections using markdown-style headers."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        header_pattern: str = r"^(#{1,6}\s|\w+\n[=-]+)",
        include_header: bool = True,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.header_pattern = header_pattern
        self.include_header = include_header

    def chunk(self, documents: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        for doc in documents:
            sections = self._split_by_headers(doc.page_content)
            current_chunks: list[str] = []
            current_size = 0
            section_index = 0

            for header, content in sections:
                section_text = f"{header}\n{content}" if self.include_header else content
                section_len = len(section_text)

                if current_size + section_len > self.chunk_size and current_chunks:
                    merged = "\n\n".join(current_chunks)
                    chunk_doc = Document(
                        page_content=merged,
                        metadata={
                            **doc.metadata,
                            "chunk_strategy": "section_aware",
                            "chunk_index": len(chunks),
                            "sections": section_index,
                        },
                    )
                    chunks.append(chunk_doc)
                    current_chunks = []
                    current_size = 0

                current_chunks.append(section_text)
                current_size += section_len
                section_index += 1

            if current_chunks:
                merged = "\n\n".join(current_chunks)
                chunk_doc = Document(
                    page_content=merged,
                    metadata={
                        **doc.metadata,
                        "chunk_strategy": "section_aware",
                        "chunk_index": len(chunks),
                    },
                )
                chunks.append(chunk_doc)

        return chunks

    def _split_by_headers(self, text: str) -> list[tuple[str, str]]:
        """Split text into (header, content) pairs."""
        lines = text.split("\n")
        sections: list[tuple[str, str]] = []
        current_header = ""
        current_lines: list[str] = []

        for line in lines:
            if re.match(self.header_pattern, line):
                if current_lines:
                    sections.append((current_header, "\n".join(current_lines).strip()))
                current_header = line.strip()
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            sections.append((current_header, "\n".join(current_lines).strip()))

        return sections
