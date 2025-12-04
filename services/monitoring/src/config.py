"""Configuration for monitoring service."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Monitoring service configuration."""

    # Drift detection thresholds
    psi_threshold: float = 0.2  # PSI > 0.2 indicates significant drift
    kl_threshold: float = 0.1  # KL divergence threshold

    # Monitoring settings
    drift_check_threshold: int = 100  # Check drift after N samples
    min_samples_for_drift: int = 50  # Minimum samples needed

    # Service settings
    host: str = "0.0.0.0"
    port: int = 8001

    class Config:
        env_prefix = "MONITORING_"


settings = Settings()
