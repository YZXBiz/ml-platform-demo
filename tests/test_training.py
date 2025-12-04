"""Tests for training service."""

import numpy as np
import pandas as pd
import pytest

from services.training.src.train import (
    create_feature_pipeline,
    generate_synthetic_data,
    train_model,
)


class TestDataGeneration:
    """Tests for synthetic data generation."""

    def test_generate_synthetic_data_shape(self):
        """Test that generated data has correct shape."""
        data = generate_synthetic_data(n_samples=1000, fraud_ratio=0.1)

        assert len(data) == 1000
        assert "is_fraud" in data.columns
        assert data["is_fraud"].sum() == 100  # 10% fraud rate

    def test_generate_synthetic_data_columns(self):
        """Test that generated data has all required columns."""
        data = generate_synthetic_data(n_samples=100)

        required_columns = [
            "transaction_amount",
            "transaction_hour",
            "days_since_last_transaction",
            "transaction_count_24h",
            "distance_from_home",
            "is_foreign",
            "is_fraud",
        ]
        for col in required_columns:
            assert col in data.columns

    def test_generate_synthetic_data_fraud_distribution(self):
        """Test that fraud and legitimate transactions have different distributions."""
        data = generate_synthetic_data(n_samples=10000, fraud_ratio=0.5)

        fraud = data[data["is_fraud"] == 1]
        legitimate = data[data["is_fraud"] == 0]

        # Fraud transactions should have higher amounts on average
        assert fraud["transaction_amount"].mean() > legitimate["transaction_amount"].mean()

        # Fraud transactions should have higher distance from home
        assert fraud["distance_from_home"].mean() > legitimate["distance_from_home"].mean()


class TestFeaturePipeline:
    """Tests for feature preprocessing pipeline."""

    def test_feature_pipeline_transform(self):
        """Test that feature pipeline transforms data correctly."""
        data = generate_synthetic_data(n_samples=100)
        feature_cols = [
            "transaction_amount",
            "transaction_hour",
            "days_since_last_transaction",
            "transaction_count_24h",
            "distance_from_home",
            "is_foreign",
        ]

        pipeline = create_feature_pipeline()
        transformed = pipeline.fit_transform(data[feature_cols])

        # Check output shape
        assert transformed.shape[0] == 100

    def test_feature_pipeline_scaling(self):
        """Test that numeric features are scaled."""
        data = generate_synthetic_data(n_samples=1000)
        feature_cols = [
            "transaction_amount",
            "transaction_hour",
            "days_since_last_transaction",
            "transaction_count_24h",
            "distance_from_home",
            "is_foreign",
        ]

        pipeline = create_feature_pipeline()
        transformed = pipeline.fit_transform(data[feature_cols])

        # Scaled features should have mean close to 0 and std close to 1
        # (for the numeric columns)
        assert np.abs(transformed[:, 0].mean()) < 0.1
        assert np.abs(transformed[:, 0].std() - 1) < 0.1


class TestModelTraining:
    """Tests for model training."""

    def test_train_model_returns_pipeline(self):
        """Test that train_model returns a valid pipeline."""
        pipeline, metrics = train_model(n_estimators=10, max_depth=3)

        assert pipeline is not None
        assert hasattr(pipeline, "predict")
        assert hasattr(pipeline, "predict_proba")

    def test_train_model_returns_metrics(self):
        """Test that train_model returns evaluation metrics."""
        _, metrics = train_model(n_estimators=10, max_depth=3)

        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics

        # Metrics should be between 0 and 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1

    def test_model_predictions(self):
        """Test that model makes valid predictions."""
        pipeline, _ = train_model(n_estimators=10, max_depth=3)

        # Create test data
        test_data = pd.DataFrame(
            {
                "transaction_amount": [100.0, 5000.0],
                "transaction_hour": [14, 2],
                "days_since_last_transaction": [1.0, 0.1],
                "transaction_count_24h": [3, 10],
                "distance_from_home": [5.0, 500.0],
                "is_foreign": [0, 1],
            }
        )

        predictions = pipeline.predict(test_data)
        probabilities = pipeline.predict_proba(test_data)

        assert len(predictions) == 2
        assert all(p in [0, 1] for p in predictions)
        assert probabilities.shape == (2, 2)
        assert all(0 <= p <= 1 for p in probabilities.flatten())
