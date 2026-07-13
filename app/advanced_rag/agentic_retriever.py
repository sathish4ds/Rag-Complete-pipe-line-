from __future__ import annotations

from typing import Any

import structlog
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import Tool

from app.llm.base import LLMProvider
from app.retrieval.base import Retriever

logger = structlog.get_logger(__name__)


class AgenticRetriever:
    """Agentic retrieval with tool calling for complex queries."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        web_search_fn: callable | None = None,
        calculator_fn: callable | None = None,
        sql_fn: callable | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self._tools = self._build_tools(web_search_fn, calculator_fn, sql_fn)
        self._agent: AgentExecutor | None = None

    def _build_tools(
        self,
        web_search: callable | None,
        calculator: callable | None,
        sql_query: callable | None,
    ) -> list[Tool]:
        tools = [
            Tool(
                name="vector_search",
                func=lambda q: "\n\n".join(
                    d.page_content for d in self.retriever.retrieve(q, top_k=5)
                ),
                description="Search the document vector store for relevant information.",
            ),
        ]

        if web_search:

            def _web_search(q: str) -> str:
                try:
                    result = web_search(q)
                    return str(result)[:2000]
                except Exception as e:
                    return f"Web search failed: {e}"

            tools.append(
                Tool(
                    name="web_search",
                    func=_web_search,
                    description="Search the web for current information.",
                )
            )

        if calculator:
            tools.append(
                Tool(
                    name="calculator",
                    func=calculator,
                    description="Perform mathematical calculations.",
                )
            )

        if sql_query:
            tools.append(
                Tool(
                    name="sql_database",
                    func=sql_query,
                    description="Query a SQL database for structured data.",
                )
            )

        return tools

    def _get_agent(self) -> AgentExecutor:
        if self._agent is not None:
            return self._agent

        prompt = (
            "You are a helpful RAG agent with access to multiple tools. "
            "Use vector_search for document retrieval, web_search for current info, "
            "calculator for math, and sql_database for structured data queries. "
            "Be thorough and provide citations when possible."
        )

        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

        chat_prompt = ChatPromptTemplate.from_messages([
            ("system", prompt),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        langchain_llm = self.llm.to_langchain()
        agent = create_tool_calling_agent(langchain_llm, self._tools, chat_prompt)
        self._agent = AgentExecutor(
            agent=agent,
            tools=self._tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5,
        )
        return self._agent

    def answer(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Run agentic retrieval."""
        try:
            agent = self._get_agent()
            result = agent.invoke({"input": query})
            return {
                "answer": result.get("output", ""),
                "intermediate_steps": result.get("intermediate_steps", []),
                "strategy": "agentic",
            }
        except Exception as e:
            logger.error("agentic_retrieval_failed", error=str(e))
            return {
                "answer": f"Agentic retrieval failed: {e}",
                "strategy": "agentic",
                "error": str(e),
            }
