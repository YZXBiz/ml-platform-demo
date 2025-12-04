"""Configuration for serving service."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Serving service configuration."""

    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "fraud-detector"
    model_version: str = "1"
    model_uri: str = "models:/fraud-detector/1"

    host: str = "0.0.0.0"
    port: int = 8000

    class Config:
        env_prefix = "SERVING_"


settings = Settings()
