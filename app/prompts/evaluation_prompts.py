from langchain_core.prompts import ChatPromptTemplate

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are evaluating faithfulness. Determine if the answer contains any "
        "claims not supported by the context. List unsupported claims if any.",
    ),
    (
        "human",
        "Context: {context}\n\nAnswer: {answer}\n\nUnsupported claims:",
    ),
])

ANSWER_RELEVANCY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rate how well the answer addresses the question on a scale of 1-5. "
        "Consider completeness, directness, and relevance.",
    ),
    ("human", "Question: {question}\n\nAnswer: {answer}\n\nRelevancy score:"),
])

HALLUCINATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Identify any hallucinated content in the answer—information not present "
        "in or contradicted by the context. List each hallucination.",
    ),
    (
        "human",
        "Context: {context}\n\nAnswer: {answer}\n\nHallucinations:",
    ),
])
