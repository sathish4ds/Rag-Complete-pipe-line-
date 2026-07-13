"""Custom RAG pipeline with specific configuration."""
from dataclasses import dataclass, field
from typing import Any

from app.chunking import SemanticChunker
from app.evaluation import EvaluationReport, RAGASEvaluator
from app.observability import LangSmithTracker, LatencyMonitor
from app.reranking import CrossEncoderReranker, RerankingPipeline
from app.retrieval import DenseRetriever, HybridRetriever, RetrievalPipeline


@dataclass
class RAGConfig:
    chunk_size: int = 512
    chunk_overlap: int = 128
    embedding_model: str = "text-embedding-3-large"
    vector_db: str = "chroma"
    retrieval_top_k: int = 20
    final_k: int = 5
    llm_model: str = "gpt-4o-mini"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranking: bool = True
    use_hybrid_search: bool = True
    enable_tracing: bool = True


class CustomPipeline:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.monitor = LatencyMonitor()
        self.tracker = LangSmithTracker() if config.enable_tracing else None

    def run(self, query: str) -> dict[str, Any]:
        with self.monitor.time("total_pipeline"):
            # Build and execute retrieval pipeline
            # ... (custom logic here)
            pass

        return {
            "query": query,
            "latency_stats": self.monitor.summary(),
        }


def main():
    config = RAGConfig(
        chunk_size=256,
        retrieval_top_k=20,
        final_k=5,
        use_reranking=True,
    )
    pipeline = CustomPipeline(config)
    result = pipeline.run("What is RAG?")
    print(f"Pipeline result: {result}")


if __name__ == "__main__":
    main()
