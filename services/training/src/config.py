"""Configuration for training service."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Training service configuration."""

    mlflow_tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "fraud-detection"
    model_name: str = "fraud-detector"

    class Config:
        env_prefix = "TRAINING_"


settings = Settings()
