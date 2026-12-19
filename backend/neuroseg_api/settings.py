"""Runtime configuration from environment variables (prefix ``NEUROSEG_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_MODELS = Path(__file__).resolve().parents[2] / "models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEUROSEG_", env_file=".env", extra="ignore")

    env: str = "development"
    log_level: str = "INFO"
    log_json: bool = True

    models_dir: Path = _REPO_MODELS
    default_model: str = "unet_resnet34"
    onnx_threads: int = Field(default=2, ge=1, le=64)
    mc_samples: int = Field(default=10, ge=2, le=50)
    gradcam_enabled: bool = True
    warmup: bool = True  # load the default model at startup

    # Queue / storage. No redis_url → in-process queue + memory store (single process only).
    redis_url: str | None = None
    # Memory mode always runs the worker in-process; with Redis only if this is set.
    run_worker_in_api: bool = False
    worker_concurrency: int = Field(default=1, ge=1, le=8)
    result_ttl_s: int = Field(default=1800, ge=60, le=86400)  # session lifetime of results
    input_ttl_s: int = Field(default=300, ge=30, le=3600)  # uploads wait at most this long
    job_timeout_s: float = 120.0

    # Upload limits
    max_upload_mb: float = 10.0
    max_side_px: int = 2048
    min_side_px: int = 32

    # Rate limits: requests per window per client
    rate_limit_segment: int = 20
    rate_limit_default: int = 240
    rate_limit_window_s: int = 60
    trust_proxy_headers: bool = False

    cors_origins: list[str] = ["http://localhost:3000"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
