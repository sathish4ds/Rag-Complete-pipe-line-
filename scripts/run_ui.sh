#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f ".env" ]; then
    echo "Error: .env file not found."
    exit 1
fi

echo "Starting RAG UI..."
streamlit run app/ui/app.py --server.port 8501 --server.address 0.0.0.0
