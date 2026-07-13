# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Document Ingestion Experiments
# 
# Compare different document parsers and loaders for various file formats.

# %%
import sys
sys.path.insert(0, "..")

from pathlib import Path
from app.ingestion import load_document, get_loader, PDFLoader

# %% [markdown]
# ## 1. Load Different Document Types

# %%
sample_dir = Path("../data/sample_docs")
sample_dir.mkdir(parents=True, exist_ok=True)

# Create sample files
sample_dir.joinpath("sample.txt").write_text(
    "This is a sample text document.\nIt has multiple lines.\nFor testing RAG ingestion."
)
sample_dir.joinpath("sample.md").write_text(
    "# Sample Markdown\n\n## Section 1\n\nThis is a markdown document.\n\n## Section 2\n\nMore content here."
)
sample_dir.joinpath("sample.json").write_text(
    '{"title": "Sample JSON", "content": "This is JSON content", "metadata": {"key": "value"}}'
)

# %% [markdown]
# ## 2. Parse Each Format

# %%
for ext in ["txt", "md", "json"]:
    filepath = sample_dir / f"sample.{ext}"
    docs = load_document(filepath)
    print(f"\n{'='*50}")
    print(f"Format: {ext.upper()} | Documents: {len(docs)}")
    print(f"{'='*50}")
    for i, doc in enumerate(docs):
        print(f"  [{i+1}] {doc.page_content[:150]}...")
        print(f"      Metadata: {doc.metadata}")

# %% [markdown]
# ## 3. PDF Loading Comparison

# %%
print("\nPDF loaders available:")
print("  - PyMuPDF (default): Fast, good text extraction")
print("  - pdfplumber: Better for tables and numbers")
print("  - docling: Deep learning based extraction")

pdf_loader = PDFLoader(strategy="pymupdf")
print(f"\nPyMuPDF loader initialized: {pdf_loader}")

# %% [markdown]
# ## 4. Metadata Extraction

# %%
from app.ingestion.metadata_extractor import MetadataExtractor

extractor = MetadataExtractor()
for ext in ["txt", "md"]:
    filepath = sample_dir / f"sample.{ext}"
    meta = extractor.extract_common(filepath)
    print(f"\n[{ext}] metadata:")
    for k, v in meta.items():
        print(f"  {k}: {v}")

# %% [markdown]
# ## Summary
# - All 8 file formats supported (PDF, DOCX, TXT, CSV, XLSX, JSON, HTML, Markdown)
# - Each format loads into LangChain Document objects
# - Metadata extraction provides file info, timestamps, and format-specific fields
