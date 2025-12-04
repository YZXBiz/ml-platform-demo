# ML Platform Demo

[![CI](https://github.com/YZXBiz/ml-platform-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/YZXBiz/ml-platform-demo/actions/workflows/ci.yml)
[![CD](https://github.com/YZXBiz/ml-platform-demo/actions/workflows/cd.yml/badge.svg)](https://github.com/YZXBiz/ml-platform-demo/actions/workflows/cd.yml)

End-to-end ML platform demonstrating production MLOps practices: training pipelines, model serving, monitoring, and CI/CD.

## Architecture

```mermaid
flowchart TB
    subgraph Training["Training Pipeline"]
        DATA[Synthetic Data] --> FEAT[Feature Engineering]
        FEAT --> TRAIN[Model Training]
        TRAIN --> REG[MLflow Registry]
    end

    subgraph Serving["Model Serving"]
        REG --> API[FastAPI Server]
        API --> PRED[/predict]
        API --> HEALTH[/health]
        API --> METRICS[/metrics]
    end

    subgraph Monitoring["Monitoring Stack"]
        METRICS --> PROM[Prometheus]
        MON[Monitoring Service] --> PROM
        PROM --> GRAF[Grafana]
        MON --> DRIFT{Drift Detection}
        DRIFT -->|PSI > 0.2| ALERT[Alert]
    end

    subgraph Infrastructure["Infrastructure"]
        DOCKER[Docker Compose]
        K8S[Kubernetes]
        TF[Terraform]
    end

    CLIENT[Client] --> API
    API --> MON
```

## Features

- **Training Service**: Sklearn pipeline with MLflow experiment tracking and model registry
- **Serving Service**: FastAPI with Prometheus metrics, health checks, batch predictions
- **Monitoring Service**: PSI/KL drift detection, Evidently reports, automated alerting
- **Infrastructure**: Docker Compose for local dev, Kubernetes manifests, Prometheus + Grafana

## Tech Stack

| Category | Technologies |
|----------|-------------|
| ML Framework | scikit-learn, MLflow |
| API | FastAPI, Pydantic, uvicorn |
| Monitoring | Evidently, Prometheus, Grafana |
| Infrastructure | Docker, Kubernetes, Terraform |
| CI/CD | GitHub Actions |
| Testing | pytest, ruff, mypy |

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager
- Docker & Docker Compose

### Local Development

```bash
# Install dependencies
make install

# Run linting
make lint

# Run tests
make test

# Start all services
make up

# View logs
make logs
```

### Access Services

| Service | URL |
|---------|-----|
| Model API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin/admin) |
| Monitoring | http://localhost:8001 |

### Train a Model

```bash
# Run training pipeline
make train

# Or via Docker
docker-compose run --rm training
```

### Make Predictions

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_amount": 150.00,
    "transaction_hour": 14,
    "days_since_last_transaction": 1.5,
    "transaction_count_24h": 3,
    "distance_from_home": 5.0,
    "is_foreign": 0
  }'
```

Response:
```json
{
  "prediction": "legitimate",
  "probability": 0.12,
  "model_version": "1"
}
```

## Project Structure

```
ml-platform-demo/
├── services/
│   ├── training/           # Model training pipeline
│   │   ├── src/
│   │   │   ├── train.py    # Training logic + MLflow
│   │   │   └── config.py   # Configuration
│   │   ├── Dockerfile
│   │   └── k8s/
│   ├── serving/            # FastAPI model server
│   │   ├── src/
│   │   │   ├── main.py     # API endpoints
│   │   │   └── config.py   # Configuration
│   │   ├── Dockerfile
│   │   └── k8s/
│   └── monitoring/         # Drift detection service
│       ├── src/
│       │   ├── main.py     # Monitoring API
│       │   ├── drift.py    # PSI/KL algorithms
│       │   └── config.py   # Configuration
│       ├── Dockerfile
│       └── k8s/
├── infrastructure/
│   ├── prometheus/         # Prometheus config + alerts
│   ├── grafana/            # Dashboards
│   └── terraform/          # IaC (optional)
├── .github/workflows/
│   ├── ci.yml              # Lint, test, build
│   └── cd.yml              # Deploy to K8s
├── tests/                  # pytest tests
├── docker-compose.yml      # Local development
├── Makefile               # Common commands
└── pyproject.toml         # Dependencies
```

## Monitoring & Alerting

### Drift Detection

The monitoring service calculates:
- **PSI (Population Stability Index)**: Detects feature distribution shift
- **KL Divergence**: Measures prediction distribution drift

Thresholds:
- PSI < 0.1: No action needed
- PSI 0.1-0.2: Monitor closely
- PSI > 0.2: Consider retraining

### Prometheus Alerts

Pre-configured alerts for:
- High prediction latency (p95 > 100ms)
- Data drift detected (PSI > 0.2)
- High fraud prediction rate (> 20%)
- Service down

### Grafana Dashboards

- **ML Platform Overview**: Latency percentiles, prediction rates, drift scores
- **Model Performance**: Accuracy metrics over time

## API Reference

### POST /predict

Single prediction request.

### POST /predict/batch

Batch predictions (max 100 requests).

### GET /health

Liveness probe.

### GET /ready

Readiness probe (checks model is loaded).

### GET /metrics

Prometheus metrics endpoint.

## Development

```bash
# Format code
make format

# Run specific tests
uv run pytest tests/test_training.py -v

# Build Docker images
make build

# Deploy to Kubernetes
make deploy
```

## License

MIT
