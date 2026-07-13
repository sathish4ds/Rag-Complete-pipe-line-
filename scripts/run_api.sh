#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "Error: .env file not found. Copy .env.example to .env and configure."
    exit 1
fi

source .env 2>/dev/null || true

echo "Starting RAG API server..."
uvicorn app.api.server:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000} --workers ${API_WORKERS:-4} --log-level ${LOG_LEVEL:-info}
