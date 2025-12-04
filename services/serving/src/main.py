"""FastAPI model serving application.

Production-ready model server with:
- Health check endpoints (/health, /ready)
- Prometheus metrics (/metrics)
- Request validation with Pydantic
- Structured logging
- Graceful shutdown handling
"""

import time
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .config import settings

logger = structlog.get_logger()

# Prometheus metrics
PREDICTION_COUNTER = Counter(
    "model_predictions_total",
    "Total number of predictions",
    ["model_name", "prediction"],
)
PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Prediction latency in seconds",
    ["model_name"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
REQUEST_COUNTER = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

# Global model reference
model: Any = None


class PredictionRequest(BaseModel):
    """Input schema for fraud detection prediction."""

    transaction_amount: float = Field(..., gt=0, description="Transaction amount in dollars")
    transaction_hour: int = Field(..., ge=0, le=23, description="Hour of transaction (0-23)")
    days_since_last_transaction: float = Field(..., ge=0, description="Days since last transaction")
    transaction_count_24h: int = Field(..., ge=0, description="Transactions in last 24 hours")
    distance_from_home: float = Field(..., ge=0, description="Distance from home in miles")
    is_foreign: int = Field(..., ge=0, le=1, description="1 if international transaction")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "transaction_amount": 150.00,
                    "transaction_hour": 14,
                    "days_since_last_transaction": 1.5,
                    "transaction_count_24h": 3,
                    "distance_from_home": 5.0,
                    "is_foreign": 0,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Output schema for fraud detection prediction."""

    prediction: str = Field(..., description="'fraud' or 'legitimate'")
    probability: float = Field(..., ge=0, le=1, description="Probability of fraud")
    model_version: str = Field(..., description="Model version used for prediction")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_version: str | None


def load_model() -> Any:
    """Load model from MLflow registry."""
    logger.info("Loading model from MLflow", model_uri=settings.model_uri)
    try:
        loaded_model = mlflow.sklearn.load_model(settings.model_uri)
        logger.info("Model loaded successfully")
        return loaded_model
    except Exception as e:
        logger.error("Failed to load model", error=str(e))
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    global model
    logger.info("Starting model server")

    # Load model on startup
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = load_model()

    yield

    # Cleanup on shutdown
    logger.info("Shutting down model server")


app = FastAPI(
    title="Fraud Detection API",
    description="Production ML model serving for fraud detection",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Middleware to track request metrics."""
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time

    REQUEST_COUNTER.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()

    return response


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Liveness probe - is the service running?"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        model_version=settings.model_version,
    )


@app.get("/ready", response_model=HealthResponse, tags=["Health"])
async def readiness_check() -> HealthResponse:
    """Readiness probe - is the service ready to serve traffic?"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return HealthResponse(
        status="ready",
        model_loaded=True,
        model_version=settings.model_version,
    )


@app.get("/metrics", tags=["Monitoring"])
async def metrics() -> PlainTextResponse:
    """Prometheus metrics endpoint."""
    return PlainTextResponse(
        content=generate_latest(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest) -> PredictionResponse:
    """Generate fraud prediction for a transaction."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Convert request to DataFrame
    input_data = pd.DataFrame([request.model_dump()])

    # Track prediction latency
    with PREDICTION_LATENCY.labels(model_name=settings.model_name).time():
        # Get prediction and probability
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        fraud_probability = float(probabilities[1])

    # Track prediction counts
    prediction_label = "fraud" if prediction == 1 else "legitimate"
    PREDICTION_COUNTER.labels(
        model_name=settings.model_name,
        prediction=prediction_label,
    ).inc()

    logger.info(
        "Prediction made",
        prediction=prediction_label,
        probability=fraud_probability,
        transaction_amount=request.transaction_amount,
    )

    return PredictionResponse(
        prediction=prediction_label,
        probability=fraud_probability,
        model_version=settings.model_version,
    )


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(requests: list[PredictionRequest]) -> list[PredictionResponse]:
    """Generate fraud predictions for multiple transactions."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(requests) > 100:
        raise HTTPException(status_code=400, detail="Maximum batch size is 100")

    # Convert requests to DataFrame
    input_data = pd.DataFrame([r.model_dump() for r in requests])

    with PREDICTION_LATENCY.labels(model_name=settings.model_name).time():
        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

    responses = []
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        prediction_label = "fraud" if pred == 1 else "legitimate"
        PREDICTION_COUNTER.labels(
            model_name=settings.model_name,
            prediction=prediction_label,
        ).inc()

        responses.append(
            PredictionResponse(
                prediction=prediction_label,
                probability=float(prob[1]),
                model_version=settings.model_version,
            )
        )

    return responses
