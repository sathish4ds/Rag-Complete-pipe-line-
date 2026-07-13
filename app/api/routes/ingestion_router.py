from __future__ import annotations

from pathlib import Path

import structlog
from fastapi import APIRouter

from app.api.schemas.ingestion import DeleteRequest, IngestRequest, IngestResponse
from app.chunking import get_chunker
from app.config.settings import settings
from app.embeddings import get_embedder
from app.ingestion import load_document
from app.utils.exceptions import IngestionError
from app.vectordb import get_vectordb

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/ingest", tags=["ingestion"])


@router.post("", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest) -> IngestResponse:
    """Ingest documents into the vector store."""
    errors: list[str] = []
    all_documents = []

    for fp in request.file_paths:
        path = Path(fp)
        if not path.exists():
            errors.append(f"File not found: {fp}")
            continue
        try:
            docs = load_document(path)
            all_documents.extend(docs)
            logger.info("document_loaded", file=fp, chunks=len(docs))
        except IngestionError as e:
            errors.append(f"Failed to load {fp}: {e}")

    if not all_documents:
        return IngestResponse(status="error", errors=errors)

    chunker = get_chunker(
        request.chunk_strategy,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )
    chunks = chunker.chunk(all_documents)
    logger.info("chunking_complete", input=len(all_documents), output=len(chunks))

    embedder = get_embedder("openai" if "openai" in request.embedding_model else "huggingface")
    vectordb = get_vectordb(
        request.vector_db_type,
        collection_name=settings.chroma_collection_name,
        persist_directory=settings.get_chroma_persist_dir(),
        embedding_function=embedder.to_langchain(),
    )

    ids = vectordb.add_documents(chunks)
    logger.info("documents_indexed", count=len(ids))

    return IngestResponse(
        status="success",
        num_documents=len(all_documents),
        num_chunks=len(chunks),
        collection_name=settings.chroma_collection_name,
        errors=errors,
    )


@router.delete("")
async def delete_documents(request: DeleteRequest) -> dict:
    """Delete documents from the vector store."""
    vectordb = get_vectordb(
        "chroma",
        collection_name=request.collection_name,
    )
    if request.ids:
        vectordb.delete_documents(request.ids)
    else:
        vectordb.delete_collection()
    return {"status": "deleted", "ids": request.ids}
