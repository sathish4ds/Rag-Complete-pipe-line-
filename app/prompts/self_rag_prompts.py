from langchain_core.prompts import ChatPromptTemplate

SELF_RAG_CHECK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are evaluating whether a retrieved document is relevant to answering "
        "a question. Respond with only 'yes' or 'no'.",
    ),
    ("human", "Question: {question}\n\nDocument: {document}\n\nRelevant:"),
])

SELF_RAG_GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question based on the provided context. If the context is not "
        "relevant or sufficient, indicate that clearly.",
    ),
    ("human", "Context: {context}\n\nQuestion: {question}\n\nAnswer:"),
])

SELF_RAG_CRITIQUE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Evaluate if the answer is well-supported by the context. Identify any "
        "parts that are not grounded in the provided context. "
        "Respond with 'supported', 'unsupported', or 'partially_supported'.",
    ),
    (
        "human",
        "Question: {question}\n\nContext: {context}\n\nAnswer: {answer}\n\nEvaluation:",
    ),
])
