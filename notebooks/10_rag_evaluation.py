# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # RAG Evaluation with RAGAS
# 
# Comprehensive evaluation using RAGAS and DeepEval metrics.

# %%
import sys
sys.path.insert(0, "..")

from app.evaluation import RAGASEvaluator, DeepEvalEvaluator, EvaluationReport

# %% [markdown]
# ## Sample Evaluation Data

# %%
questions = [
    "What is RAG?",
    "How does chunking help?",
]
answers = [
    "RAG combines retrieval and generation for accurate question answering.",
    "Chunking splits documents into smaller pieces for efficient retrieval and embedding.",
]
contexts = [
    ["Retrieval-Augmented Generation (RAG) combines retrieval from a knowledge base with text generation to produce accurate answers."],
    ["Chunking divides documents into smaller segments, enabling efficient embedding and retrieval of relevant information."],
]

# %% [markdown]
# ## Evaluate with RAGAS

# %%
try:
    evaluator = RAGASEvaluator(metrics=["faithfulness", "answer_relevancy", "context_precision", "context_recall"])
    results = evaluator.evaluate_batch(questions, answers, contexts)
    report = EvaluationReport(results)
    
    print("RAGAS Evaluation Results")
    print("="*50)
    for i, result in enumerate(results):
        print(f"\nQuestion {i+1}: {questions[i]}")
        print(f"  Total Score: {result.total_score:.3f}")
        for metric in result.metrics:
            print(f"  - {metric.name}: {metric.score:.3f}")
    
    print(f"\n\nSummary:")
    summary = report.summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")

except ImportError:
    print("RAGAS not installed. Install with: pip install ragas")

# %% [markdown]
# ## Generate Report

# %%
md_report = report.to_markdown()
print(md_report[:500])

# %%
json_report = report.to_json()
print("\nJSON report generated successfully")

# %% [markdown]
# ## Key Metrics Explained
# - **Faithfulness**: Are all claims in the answer supported by context?
# - **Answer Relevancy**: How relevant is the answer to the question?
# - **Context Precision**: Are retrieved documents relevant?
# - **Context Recall**: Are all relevant documents retrieved?
# - **Hallucination Score**: How much ungrounded content exists?
