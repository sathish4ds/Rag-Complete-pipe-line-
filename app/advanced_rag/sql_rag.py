from __future__ import annotations

from typing import Any

import structlog
from sqlalchemy import create_engine, text

from app.llm.base import LLMProvider

logger = structlog.get_logger(__name__)


class SQLRAG:
    """Text-to-SQL RAG: natural language to SQL query execution."""

    def __init__(
        self,
        llm: LLMProvider,
        connection_string: str = "sqlite:///data/rag.db",
        schema_description: str = "",
    ) -> None:
        self.llm = llm
        self.connection_string = connection_string
        self.schema_description = schema_description
        self._engine = create_engine(connection_string)

    def query(self, question: str, **kwargs: Any) -> dict[str, Any]:
        """Convert question to SQL, execute, and format result."""
        sql = self._generate_sql(question)

        if not sql:
            return {"answer": "Could not generate SQL query.", "sql": "", "error": True}

        result, error = self._execute_sql(sql)

        if error:
            return {"answer": f"Query execution failed: {error}", "sql": sql, "error": True}

        answer = self._format_answer(question, sql, result)

        return {
            "answer": answer,
            "sql": sql,
            "result": result,
            "error": False,
        }

    def _generate_sql(self, question: str) -> str:
        prompt = (
            f"Given the following database schema, generate a SQL query to answer the question.\n\n"
            f"Schema:\n{self.schema_description}\n\n"
            f"Question: {question}\n\n"
            f"Return only the SQL query without explanation."
        )
        try:
            response = self.llm.generate(prompt).strip()
            sql = response.replace("```sql", "").replace("```", "").strip()
            logger.info("sql_generated", sql=sql)
            return sql
        except Exception as e:
            logger.error("sql_generation_failed", error=str(e))
            return ""

    def _execute_sql(self, sql: str) -> tuple[list[dict[str, Any]] | None, str | None]:
        try:
            with self._engine.connect() as conn:
                result = conn.execute(text(sql))
                rows = result.fetchall()
                columns = result.keys()
                return [dict(zip(columns, row)) for row in rows], None
        except Exception as e:
            return None, str(e)

    def _format_answer(self, question: str, sql: str, result: list[dict[str, Any]] | None) -> str:
        prompt = (
            f"Summarize the SQL query result to answer the question.\n\n"
            f"Question: {question}\nSQL: {sql}\nResult: {result}\n\nAnswer:"
        )
        try:
            return self.llm.generate(prompt)
        except Exception:
            return str(result)
