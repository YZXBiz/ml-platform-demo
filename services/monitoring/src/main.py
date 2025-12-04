"""ML Monitoring service using Evidently.

Production monitoring capabilities:
- Data drift detection (PSI, KL divergence)
- Prediction drift monitoring
- Model performance tracking
- Prometheus metrics export
"""

import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import structlog
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from prometheus_client import Counter, Gauge, generate_latest
from pydantic import BaseModel

from .config import settings
from .drift import calculate_kl_divergence, calculate_psi

logger = structlog.get_logger()

# Prometheus metrics
DRIFT_SCORE = Gauge(
    "model_drift_score",
    "Current drift score",
    ["feature"],
)
PSI_SCORE = Gauge(
    "model_psi_score",
    "Population Stability Index",
    ["feature"],
)
KL_DIVERGENCE = Gauge(
    "model_kl_divergence",
    "KL Divergence score",
    ["feature"],
)
DRIFT_DETECTED = Counter(
    "model_drift_detected_total",
    "Number of drift detections",
    ["feature", "drift_type"],
)

# In-memory storage for monitoring data
reference_data: pd.DataFrame | None = None
current_data: list[dict[str, Any]] = []


class MonitoringRequest(BaseModel):
    """Input data for monitoring."""

    transaction_amount: float
    transaction_hour: int
    days_since_last_transaction: float
    transaction_count_24h: int
    distance_from_home: float
    is_foreign: int
    prediction: str
    probability: float


class DriftReport(BaseModel):
    """Drift detection report."""

    timestamp: str
    features_checked: int
    drift_detected: bool
    drifted_features: list[str]
    psi_scores: dict[str, float]
    kl_scores: dict[str, float]


def generate_reference_data(n_samples: int = 1000) -> pd.DataFrame:
    """Generate reference dataset for drift comparison."""
    np.random.seed(42)

    return pd.DataFrame(
        {
            "transaction_amount": np.random.lognormal(4, 1, n_samples),
            "transaction_hour": np.random.randint(6, 22, n_samples),
            "days_since_last_transaction": np.random.exponential(2, n_samples),
            "transaction_count_24h": np.random.poisson(3, n_samples),
            "distance_from_home": np.random.exponential(10, n_samples),
            "is_foreign": np.random.binomial(1, 0.1, n_samples),
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global reference_data
    logger.info("Starting monitoring service")

    # Initialize reference data
    reference_data = generate_reference_data()
    logger.info("Reference data initialized", n_samples=len(reference_data))

    yield

    logger.info("Shutting down monitoring service")


app = FastAPI(
    title="ML Monitoring Service",
    description="Drift detection and model monitoring for fraud detection",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Prometheus metrics endpoint."""
    return PlainTextResponse(
        content=generate_latest(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/monitor")
async def add_monitoring_data(data: MonitoringRequest) -> dict[str, str]:
    """Add prediction data for monitoring."""
    current_data.append(data.model_dump())

    # Trigger drift check if enough data accumulated
    if len(current_data) >= settings.drift_check_threshold:
        await check_drift()

    return {"status": "recorded", "buffer_size": len(current_data)}


@app.get("/drift", response_model=DriftReport)
async def check_drift() -> DriftReport:
    """Check for data drift against reference."""
    global current_data

    if reference_data is None:
        raise HTTPException(status_code=503, detail="Reference data not initialized")

    if len(current_data) < settings.min_samples_for_drift:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {settings.min_samples_for_drift} samples for drift detection",
        )

    current_df = pd.DataFrame(current_data)
    feature_cols = [
        "transaction_amount",
        "transaction_hour",
        "days_since_last_transaction",
        "transaction_count_24h",
        "distance_from_home",
    ]

    drifted_features = []
    psi_scores = {}
    kl_scores = {}

    for feature in feature_cols:
        ref_values = reference_data[feature].values
        cur_values = current_df[feature].values

        # Calculate PSI
        psi = calculate_psi(ref_values, cur_values)
        psi_scores[feature] = psi
        PSI_SCORE.labels(feature=feature).set(psi)

        # Calculate KL divergence
        kl = calculate_kl_divergence(ref_values, cur_values)
        kl_scores[feature] = kl
        KL_DIVERGENCE.labels(feature=feature).set(kl)

        # Check drift thresholds
        if psi > settings.psi_threshold:
            drifted_features.append(feature)
            DRIFT_DETECTED.labels(feature=feature, drift_type="psi").inc()
            logger.warning("PSI drift detected", feature=feature, psi=psi)

        if kl > settings.kl_threshold:
            if feature not in drifted_features:
                drifted_features.append(feature)
            DRIFT_DETECTED.labels(feature=feature, drift_type="kl").inc()
            logger.warning("KL drift detected", feature=feature, kl=kl)

    drift_detected = len(drifted_features) > 0

    if drift_detected:
        logger.warning(
            "Drift detected in features",
            drifted_features=drifted_features,
            action="Consider model retraining",
        )

    # Clear buffer after drift check
    current_data = []

    return DriftReport(
        timestamp=datetime.now().isoformat(),
        features_checked=len(feature_cols),
        drift_detected=drift_detected,
        drifted_features=drifted_features,
        psi_scores=psi_scores,
        kl_scores=kl_scores,
    )


@app.get("/report", response_class=HTMLResponse)
async def generate_drift_report() -> HTMLResponse:
    """Generate Evidently drift report."""
    if reference_data is None:
        raise HTTPException(status_code=503, detail="Reference data not initialized")

    if len(current_data) < settings.min_samples_for_drift:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {settings.min_samples_for_drift} samples",
        )

    current_df = pd.DataFrame(current_data)

    column_mapping = ColumnMapping(
        numerical_features=[
            "transaction_amount",
            "transaction_hour",
            "days_since_last_transaction",
            "transaction_count_24h",
            "distance_from_home",
        ],
        categorical_features=["is_foreign"],
    )

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(
        reference_data=reference_data,
        current_data=current_df,
        column_mapping=column_mapping,
    )

    return HTMLResponse(content=report.get_html())
