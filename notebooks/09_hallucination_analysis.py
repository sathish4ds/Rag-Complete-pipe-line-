# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Hallucination Analysis
# 
# Detect and score hallucinations in RAG-generated answers.

# %%
import sys
sys.path.insert(0, "..")

from app.evaluation.metrics.hallucination_score import hallucination_score
from app.evaluation.metrics.faithfulness import faithfulness
from app.evaluation.metrics.groundedness import groundedness

# %% [markdown]
# ## Test Cases

# %%
test_cases = [
    {
        "question": "What is RAG?",
        "answer": "RAG stands for Retrieval-Augmented Generation, combining retrieval with generation.",
        "contexts": ["Retrieval-Augmented Generation (RAG) combines retrieval from a knowledge base with text generation."],
        "expected": "faithful"
    },
    {
        "question": "What did Einstein discover?",
        "answer": "Einstein discovered penicillin in 1928.",
        "contexts": ["Albert Einstein developed the theory of relativity."],
        "expected": "hallucinated"
    },
    {
        "question": "What is Python?",
        "answer": "Python is a programming language and also a type of snake. It was created by Guido van Rossum.",
        "contexts": ["Python is a high-level programming language created by Guido van Rossum."],
        "expected": "partially_hallucinated"
    },
]

# %%
print("Hallucination Analysis")
print("="*60)
for case in test_cases:
    h_score = hallucination_score(case["question"], case["contexts"], case["answer"])
    f_score = faithfulness(case["question"], case["contexts"], case["answer"])
    g_score = groundedness(case["question"], case["contexts"], case["answer"])
    
    print(f"\nQ: {case['question']}")
    print(f"A: {case['answer']}")
    print(f"Expected: {case['expected']}")
    print(f"  Hallucination Score: {h_score:.2f} (0=no hallucination, 1=fully hallucinated)")
    print(f"  Faithfulness Score:  {f_score:.2f} (1=fully faithful)")
    print(f"  Groundedness Score:  {g_score:.2f} (1=fully grounded)")

# %% [markdown]
# ## Summary
# - Hallucination score > 0.3: Likely contains hallucinations
# - Faithfulness < 0.7: Answer not well-supported by context
# - Groundedness < 0.5: Significant ungrounded content
# - Use RAGAS/DeepEval for automated evaluation
