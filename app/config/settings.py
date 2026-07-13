from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM API Keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""

    # Retrieval
    top_k_retrieval: int = 5
    top_k_reranking: int = 20
    final_k: int = 5
    reranking_model: str = "BAAI/bge-reranker-large"

    # Embedding
    embedding_model: str = "text-embedding-3-large"
    embedding_dimension: int = 256
    embedding_cache_enabled: bool = True
    embedding_batch_size: int = 32

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 128
    chunk_strategy: Literal["fixed", "recursive", "semantic", "page", "section", "sliding"] = "recursive"

    # Vector DB
    vector_db_type: Literal["chroma", "faiss", "qdrant", "weaviate"] = "chroma"
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "rag_docs"

    # Observability
    langchain_tracing_v2: bool = False
    langchain_project: str = "rag-system"
    langchain_api_key: str = ""
    mlflow_tracking_uri: str = "./mlruns"
    wandb_api_key: str = ""
    wandb_project: str = "rag-system"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    log_level: str = "INFO"

    # Paths
    data_dir: str = "data"
    chroma_path: str = "data/chroma_db"
    cache_path: str = "data/embeddings_cache"

    @property
    def root_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    def get_chroma_persist_dir(self) -> str:
        return str(self.root_dir / self.chroma_persist_dir)

    def get_cache_dir(self) -> str:
        return str(self.root_dir / self.cache_path)


settings = Settings()

os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)
os.environ.setdefault("GOOGLE_API_KEY", settings.google_api_key)

if settings.langchain_tracing_v2:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", settings.langchain_project)
    if settings.langchain_api_key:
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.langchain_api_key)
