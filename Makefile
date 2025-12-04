.PHONY: help install lint format test build push deploy clean train serve monitor

# Default target
help:
	@echo "ML Platform Demo - Available Commands"
	@echo "======================================"
	@echo ""
	@echo "Development:"
	@echo "  make install     Install dependencies with uv"
	@echo "  make lint        Run ruff and mypy"
	@echo "  make format      Format code with ruff"
	@echo "  make test        Run pytest with coverage"
	@echo ""
	@echo "Docker:"
	@echo "  make build       Build all Docker images"
	@echo "  make push        Push images to registry"
	@echo ""
	@echo "Local Development:"
	@echo "  make up          Start all services with docker-compose"
	@echo "  make down        Stop all services"
	@echo "  make logs        Tail service logs"
	@echo ""
	@echo "ML Operations:"
	@echo "  make train       Run training pipeline"
	@echo "  make serve       Start model serving"
	@echo "  make monitor     Start monitoring dashboard"
	@echo ""
	@echo "Kubernetes:"
	@echo "  make deploy      Deploy to Kubernetes"
	@echo "  make undeploy    Remove from Kubernetes"

# =============================================================================
# Development
# =============================================================================

install:
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run mypy services/

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

# =============================================================================
# Docker
# =============================================================================

IMAGE_REGISTRY ?= ghcr.io/yzxbiz
VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo "latest")

build:
	docker build -t $(IMAGE_REGISTRY)/ml-training:$(VERSION) -f services/training/Dockerfile .
	docker build -t $(IMAGE_REGISTRY)/ml-serving:$(VERSION) -f services/serving/Dockerfile .
	docker build -t $(IMAGE_REGISTRY)/ml-monitoring:$(VERSION) -f services/monitoring/Dockerfile .

push:
	docker push $(IMAGE_REGISTRY)/ml-training:$(VERSION)
	docker push $(IMAGE_REGISTRY)/ml-serving:$(VERSION)
	docker push $(IMAGE_REGISTRY)/ml-monitoring:$(VERSION)

# =============================================================================
# Local Development
# =============================================================================

up:
	docker-compose up -d

down:
	docker-compose down

logs:
	docker-compose logs -f

# =============================================================================
# ML Operations
# =============================================================================

train:
	uv run python -m services.training.src.train

serve:
	uv run uvicorn services.serving.src.main:app --host 0.0.0.0 --port 8000 --reload

monitor:
	uv run python -m services.monitoring.src.main

# =============================================================================
# Kubernetes
# =============================================================================

deploy:
	kubectl apply -k infrastructure/k8s/overlays/dev

undeploy:
	kubectl delete -k infrastructure/k8s/overlays/dev

# =============================================================================
# Cleanup
# =============================================================================

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__ .coverage htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
