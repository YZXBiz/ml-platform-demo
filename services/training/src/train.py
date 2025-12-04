"""Training pipeline for fraud detection model.

This module implements a production-ready training pipeline with:
- Synthetic data generation for fraud detection
- Feature engineering pipeline
- Model training with hyperparameter logging
- MLflow experiment tracking and model registry
"""

import mlflow
import numpy as np
import pandas as pd
import structlog
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import settings

logger = structlog.get_logger()


def generate_synthetic_data(n_samples: int = 10000, fraud_ratio: float = 0.05) -> pd.DataFrame:
    """Generate synthetic fraud detection dataset.

    Features:
    - transaction_amount: Log-normal distribution, higher for fraud
    - transaction_hour: Hour of day (0-23)
    - days_since_last_transaction: Exponential distribution
    - transaction_count_24h: Number of transactions in last 24h
    - distance_from_home: Distance from usual location
    - is_foreign: Whether transaction is international
    """
    np.random.seed(42)

    n_fraud = int(n_samples * fraud_ratio)
    n_legitimate = n_samples - n_fraud

    # Legitimate transactions
    legitimate = pd.DataFrame(
        {
            "transaction_amount": np.random.lognormal(4, 1, n_legitimate),
            "transaction_hour": np.random.randint(6, 22, n_legitimate),
            "days_since_last_transaction": np.random.exponential(2, n_legitimate),
            "transaction_count_24h": np.random.poisson(3, n_legitimate),
            "distance_from_home": np.random.exponential(10, n_legitimate),
            "is_foreign": np.random.binomial(1, 0.1, n_legitimate),
            "is_fraud": 0,
        }
    )

    # Fraudulent transactions (different distributions)
    fraud = pd.DataFrame(
        {
            "transaction_amount": np.random.lognormal(6, 1.5, n_fraud),
            "transaction_hour": np.random.choice([0, 1, 2, 3, 4, 5, 23], n_fraud),
            "days_since_last_transaction": np.random.exponential(0.5, n_fraud),
            "transaction_count_24h": np.random.poisson(8, n_fraud),
            "distance_from_home": np.random.exponential(100, n_fraud),
            "is_foreign": np.random.binomial(1, 0.4, n_fraud),
            "is_fraud": 1,
        }
    )

    data = pd.concat([legitimate, fraud], ignore_index=True)
    return data.sample(frac=1, random_state=42).reset_index(drop=True)


def create_feature_pipeline() -> ColumnTransformer:
    """Create sklearn feature preprocessing pipeline."""
    numeric_features = [
        "transaction_amount",
        "transaction_hour",
        "days_since_last_transaction",
        "transaction_count_24h",
        "distance_from_home",
    ]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
        ],
        remainder="passthrough",
    )


def train_model(
    n_estimators: int = 100,
    max_depth: int = 10,
    min_samples_split: int = 5,
) -> tuple[Pipeline, dict[str, float]]:
    """Train fraud detection model with MLflow tracking.

    Args:
        n_estimators: Number of trees in the forest
        max_depth: Maximum depth of trees
        min_samples_split: Minimum samples required to split

    Returns:
        Trained pipeline and evaluation metrics
    """
    logger.info("Generating training data")
    data = generate_synthetic_data(n_samples=10000, fraud_ratio=0.05)

    feature_cols = [
        "transaction_amount",
        "transaction_hour",
        "days_since_last_transaction",
        "transaction_count_24h",
        "distance_from_home",
        "is_foreign",
    ]
    X = data[feature_cols]
    y = data["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logger.info("Creating model pipeline", n_estimators=n_estimators, max_depth=max_depth)

    pipeline = Pipeline(
        [
            ("preprocessor", create_feature_pipeline()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    logger.info("Training model")
    pipeline.fit(X_train, y_train)

    logger.info("Evaluating model")
    y_pred = pipeline.predict(X_test)

    metrics = {
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    logger.info("Model evaluation complete", **metrics)
    print(classification_report(y_test, y_pred, target_names=["legitimate", "fraud"]))

    return pipeline, metrics


def run_training_pipeline() -> None:
    """Execute full training pipeline with MLflow tracking."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.experiment_name)

    with mlflow.start_run(run_name="fraud-detection-training"):
        # Log parameters
        params = {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "model_type": "RandomForestClassifier",
        }
        mlflow.log_params(params)

        # Train model
        pipeline, metrics = train_model(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
        )

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log model to registry
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=settings.model_name,
            input_example=pd.DataFrame(
                {
                    "transaction_amount": [100.0],
                    "transaction_hour": [14],
                    "days_since_last_transaction": [1.0],
                    "transaction_count_24h": [3],
                    "distance_from_home": [5.0],
                    "is_foreign": [0],
                }
            ),
        )

        logger.info(
            "Training complete",
            run_id=mlflow.active_run().info.run_id,
            model_name=settings.model_name,
        )


if __name__ == "__main__":
    run_training_pipeline()
