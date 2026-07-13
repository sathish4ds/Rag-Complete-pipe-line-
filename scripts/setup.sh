#!/bin/bash
set -euo pipefail

echo " Setting up RAG System..."

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3.11 -m venv .venv
fi

source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Setup pre-commit hooks
echo "Setting up pre-commit hooks..."
pre-commit install

# Create data directories
echo "Creating data directories..."
mkdir -p data/chroma_db data/embeddings_cache data/sample_docs
mkdir -p logs

# Copy .env.example if .env does not exist
if [ ! -f ".env" ]; then
    echo "Creating .env from .env.example..."
    cp .env.example .env
    echo "Please edit .env with your API keys"
fi

echo ""
echo " Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Edit .env with your API keys"
echo "  2. Run 'make dev' to start the API"
echo "  3. Run 'make run-ui' to start the UI"
echo "  4. Run 'make test' to run tests"
