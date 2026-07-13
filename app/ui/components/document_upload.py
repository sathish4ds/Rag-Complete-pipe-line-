from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.documents import Document

from app.ingestion import load_document
from app.utils.exceptions import IngestionError


def render_upload_section() -> list[Document]:
    """Render document upload section."""
    st.subheader("Upload Documents")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Choose files",
            type=["pdf", "docx", "txt", "csv", "xlsx", "json", "html", "md"],
            accept_multiple_files=True,
            help="Upload documents for indexing",
        )

    with col2:
        st.caption("Supported formats:")
        for fmt in ["PDF", "DOCX", "TXT", "CSV", "XLSX", "JSON", "HTML", "Markdown"]:
            st.caption(f"- {fmt}")

    documents: list[Document] = []

    if uploaded_files:
        with st.status(f"Processing {len(uploaded_files)} files...") as status:
            for uploaded_file in uploaded_files:
                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=Path(uploaded_file.name).suffix
                    ) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name

                    docs = load_document(tmp_path)
                    documents.extend(docs)
                    st.write(f"✓ {uploaded_file.name}: {len(docs)} pages/chunks")
                    Path(tmp_path).unlink(missing_ok=True)
                except IngestionError as e:
                    st.error(f"✗ {uploaded_file.name}: {e}")
                except Exception as e:
                    st.error(f"✗ {uploaded_file.name}: Unexpected error: {e}")

            if documents:
                status.update(
                    label=f"Loaded {len(documents)} documents/chunks",
                    state="complete",
                )
            else:
                status.update(label="No documents loaded", state="error")

    if documents:
        st.success(f"Ready to index **{len(documents)}** document(s)")

    return documents
