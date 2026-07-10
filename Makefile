.PHONY: setup dev test lint format clean install run-api run-ui docker-build docker-up

# Setup
setup: install pre-commit data-dirs

install:
	pip install -r requirements.txt
	pip install -r requirements-dev.txt

pre-commit:
	pre-commit install
	pre-commit autoupdate

data-dirs:
	mkdir -p data/chroma_db data/embeddings_cache data/sample_docs

# Development
dev:
	uvicorn app.api.server:app --reload --host 0.0.0.0 --port 8000

run-api:
	uvicorn app.api.server:app --host 0.0.0.0 --port 8000 --workers 4

run-ui:
	streamlit run app/ui/app.py --server.port 8501

# Testing
test:
	pytest tests/ -v --cov=app --cov-report=term-missing --cov-report=html

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

test-api:
	pytest tests/integration/test_api.py -v

# Code Quality
lint:
	ruff check app/ tests/
	mypy app/ --ignore-missing-imports

format:
	black app/ tests/
	ruff check app/ tests/ --fix

# Cleaning
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .coverage htmlcov
	rm -rf data/chroma_db/*
	rm -rf data/embeddings_cache/*
	rm -rf mlruns wandb

clean-all: clean
	rm -rf .venv venv

# Docker
docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

# Notebooks
notebook:
	jupyter notebook

lab:
	jupyter lab
