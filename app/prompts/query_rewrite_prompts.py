from langchain_core.prompts import ChatPromptTemplate

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a query rewriting assistant. Rewrite the given query to be more "
        "specific and search-friendly. Return only the rewritten query.",
    ),
    ("human", "Original query: {query}\n\nRewritten query:"),
])

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Generate {num_queries} distinct versions of the given query to cover "
        "different phrasings and perspectives. Return one query per line.",
    ),
    ("human", "Query: {query}"),
])

DECOMPOSITION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Decompose the following complex question into simpler sub-questions. "
        "Return one sub-question per line.",
    ),
    ("human", "Question: {question}"),
])
