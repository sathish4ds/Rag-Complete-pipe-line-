from __future__ import annotations

from typing import Any

import networkx as nx
import structlog
from langchain_core.documents import Document

from app.llm.base import LLMProvider

logger = structlog.get_logger(__name__)


class GraphRAG:
    """Knowledge Graph enhanced RAG using entity extraction and graph traversal."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm
        self.graph = nx.MultiDiGraph()

    def extract_entities(self, text: str) -> list[dict[str, str]]:
        """Extract entities and relationships from text."""
        prompt = (
            f"Extract entities and their relationships from the following text. "
            f"Format as JSON list: [{{'entity': ..., 'relation': ..., 'target': ...}}]\n\nText: {text[:2000]}"
        )
        try:
            import json
            response = self.llm.generate(prompt)
            start = response.find("[")
            end = response.rfind("]") + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
            return []
        except Exception as e:
            logger.warning("entity_extraction_failed", error=str(e))
            return []

    def build_graph(self, documents: list[Document]) -> None:
        """Build knowledge graph from documents."""
        for doc in documents:
            entities = self.extract_entities(doc.page_content)
            for item in entities:
                entity = item.get("entity", "")
                relation = item.get("relation", "related_to")
                target = item.get("target", "")
                if entity and target:
                    self.graph.add_edge(entity, target, relation=relation, source=doc.metadata.get("source", ""))
        logger.info("graph_built", nodes=self.graph.number_of_nodes(), edges=self.graph.number_of_edges())

    def query(self, question: str, **kwargs: Any) -> dict[str, Any]:
        """Query using graph traversal to find relevant context."""
        entities = self.extract_entities(question)
        query_entities = [e.get("entity", "") for e in entities if e.get("entity")]

        context_chunks: list[str] = []
        for qe in query_entities:
            if qe in self.graph:
                neighbors = list(self.graph.neighbors(qe))
                for neighbor in neighbors[:5]:
                    edge_data = self.graph.get_edge_data(qe, neighbor)
                    if edge_data:
                        for _, data in edge_data.items():
                            context_chunks.append(
                                f"{qe} --[{data.get('relation', 'related')}]--> {neighbor}"
                            )

        context = "\n".join(context_chunks) if context_chunks else "No graph context found."

        from app.prompts.qa_prompts import QA_PROMPT

        prompt = QA_PROMPT.format(context=context, question=question)
        answer = self.llm.generate(prompt)

        return {
            "answer": answer,
            "graph_context": context_chunks,
            "entities_found": query_entities,
            "graph_stats": {
                "nodes": self.graph.number_of_nodes(),
                "edges": self.graph.number_of_edges(),
            },
        }

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph),
        }
