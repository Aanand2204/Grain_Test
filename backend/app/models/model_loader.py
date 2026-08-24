"""Lazy, cached model loading from Hugging Face Hub.

- Downloads happen on first use of a model and are cached on disk (hf_hub_download).
- Loaded Keras models are cached in-process (one load per model, thread-safe).
- No model is loaded at startup; only when a request needs it.
"""

import threading

import tensorflow as tf
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

from app.core.config import get_settings
from app.core.exceptions import ModelLoadError, UnknownModelError
from app.core.logging import get_logger
from app.models.custom_layers import CUSTOM_OBJECTS
from app.models.model_registry import ModelSpec, get_model_spec

logger = get_logger(__name__)

_MODEL_CACHE: dict[str, tf.keras.Model] = {}
_LOCK = threading.Lock()


def _download_checkpoint(spec: ModelSpec) -> str:
    """Download (or reuse cached) checkpoint file, returning its local path."""
    settings = get_settings()
    try:
        return hf_hub_download(
            repo_id=settings.hf_model_repo,
            filename=spec.filename,
            token=settings.hf_token,  # None for public repos (tokenless)
            cache_dir=str(settings.model_cache_dir),
        )
    except HfHubHTTPError as exc:
        raise ModelLoadError(
            f"Could not download '{spec.filename}' from '{settings.hf_model_repo}': {exc}"
        ) from exc


def get_model(model_key: str) -> tuple[tf.keras.Model, ModelSpec]:
    """Return (model, spec) for a registry key, loading + caching on first use."""
    spec = get_model_spec(model_key)
    if spec is None:
        raise UnknownModelError(f"'{model_key}' is not a known model.")

    cached = _MODEL_CACHE.get(model_key)
    if cached is not None:
        return cached, spec

    with _LOCK:
        # Re-check inside the lock in case another thread loaded it meanwhile.
        cached = _MODEL_CACHE.get(model_key)
        if cached is not None:
            return cached, spec

        logger.info("Loading model '%s' (%s)...", model_key, spec.filename)
        path = _download_checkpoint(spec)
        try:
            model = tf.keras.models.load_model(
                path, custom_objects=CUSTOM_OBJECTS, safe_mode=False
            )
        except Exception as exc:  # noqa: BLE001 — surface as a clean domain error
            raise ModelLoadError(f"Failed to deserialize '{spec.filename}': {exc}") from exc

        _MODEL_CACHE[model_key] = model
        logger.info("Model '%s' loaded and cached.", model_key)
        return model, spec


def is_loaded(model_key: str) -> bool:
    return model_key in _MODEL_CACHE
