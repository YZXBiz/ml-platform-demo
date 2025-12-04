"""Tests for serving service."""

import pytest
from fastapi.testclient import TestClient

# Note: These tests require mocking the ML model
# In a real setup, you'd use pytest fixtures to mock MLflow


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health_endpoint_structure(self):
        """Test health endpoint response structure."""
        # This would test with a mocked model
        # from services.serving.src.main import app
        # client = TestClient(app)
        # response = client.get("/health")
        # assert response.status_code == 200
        pass


class TestPredictionRequest:
    """Tests for prediction request validation."""

    def test_valid_prediction_request(self):
        """Test valid prediction request schema."""
        from services.serving.src.main import PredictionRequest

        request = PredictionRequest(
            transaction_amount=150.0,
            transaction_hour=14,
            days_since_last_transaction=1.5,
            transaction_count_24h=3,
            distance_from_home=5.0,
            is_foreign=0,
        )

        assert request.transaction_amount == 150.0
        assert request.transaction_hour == 14

    def test_invalid_transaction_amount(self):
        """Test that negative transaction amount is rejected."""
        from services.serving.src.main import PredictionRequest

        with pytest.raises(ValueError):
            PredictionRequest(
                transaction_amount=-100.0,
                transaction_hour=14,
                days_since_last_transaction=1.5,
                transaction_count_24h=3,
                distance_from_home=5.0,
                is_foreign=0,
            )

    def test_invalid_transaction_hour(self):
        """Test that invalid hour is rejected."""
        from services.serving.src.main import PredictionRequest

        with pytest.raises(ValueError):
            PredictionRequest(
                transaction_amount=100.0,
                transaction_hour=25,  # Invalid hour
                days_since_last_transaction=1.5,
                transaction_count_24h=3,
                distance_from_home=5.0,
                is_foreign=0,
            )


class TestPredictionResponse:
    """Tests for prediction response schema."""

    def test_valid_prediction_response(self):
        """Test valid prediction response."""
        from services.serving.src.main import PredictionResponse

        response = PredictionResponse(
            prediction="fraud",
            probability=0.85,
            model_version="1",
        )

        assert response.prediction == "fraud"
        assert response.probability == 0.85
