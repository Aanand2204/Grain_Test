"""Application configuration, sourced from environment variables / .env.

Nothing here is hardcoded that a deployment might need to change — HF repo,
token, MLflow URI, CORS origins and limits are all env-driven.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ (two levels up from this file: core/ -> app/ -> backend/)
BACKEND_ROOT: Path = Path(__file__).resolve().parent.parent.parent
STATIC_DIR: Path = BACKEND_ROOT / "app" / "static"
DEFAULT_MODEL_CACHE: Path = BACKEND_ROOT / ".model_cache"


class Settings(BaseSettings):
    """Runtime settings. Values come from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),  # allow field names starting with "model_"
    )

    # ── Hugging Face ──────────────────────────────────────────────────────────
    hf_token: str | None = None
    hf_model_repo: str = "vaidehibh/grain_classifier"

    # ── Model cache ───────────────────────────────────────────────────────────
    model_cache_dir: Path = DEFAULT_MODEL_CACHE

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = ""  # empty -> local ./mlruns; tracking is best-effort
    mlflow_experiment: str = "grain-classification"
    mlflow_inference_experiment: str = "grain-inference"
    enable_inference_tracking: bool = True

    # ── API / CORS ────────────────────────────────────────────────────────────
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    api_prefix: str = "/api"

    # ── Upload validation ─────────────────────────────────────────────────────
    max_upload_mb: float = 10.0
    allowed_mime_types: str = "image/jpeg,image/png,image/jpg"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def allowed_mime_list(self) -> list[str]:
        return [m.strip() for m in self.allowed_mime_types.split(",") if m.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    def static_url(self, filename: str) -> str:
        """Public URL for a file served from the static assets mount."""
        return f"{self.api_prefix}/static/{filename}"


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
