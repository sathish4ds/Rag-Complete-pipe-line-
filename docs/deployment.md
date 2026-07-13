# Deployment Guide

## Local Development

```bash
make dev        # FastAPI dev server
make run-ui     # Streamlit UI
make test       # Run tests
```

## Docker Deployment

```bash
docker compose build
docker compose up -d
```

Services:
- `rag-api` — FastAPI (port 8000)
- `rag-ui` — Streamlit (port 8501)
- `chroma` — ChromaDB (port 8001)

## Production Considerations

1. **API Keys**: Use secrets manager (AWS Secrets Manager, Vault)
2. **Scaling**: Multiple API workers with Gunicorn
3. **Vector DB**: Switch to Qdrant/Weaviate for production
4. **Caching**: Redis for embedding cache
5. **Monitoring**: Prometheus + Grafana
6. **Logging**: Centralized logging (ELK stack)
