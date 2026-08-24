"""Best-effort inference tracking. Prediction must work even if this fails.

Deliberately kept separate from ml/prediction.py so the core inference logic has
zero MLflow coupling. Does NOT log the uploaded image or any user identity — only
non-sensitive metadata (model, predicted class, confidence, timing).
"""

from app.core.config import get_settings
from app.core.logging import get_logger
from app.tracking.tracking import safe_run

logger = get_logger(__name__)


def track_prediction(
    model_key: str,
    predicted_class: str,
    confidence: float,
    inference_time_ms: float,
    gradcam_available: bool,
    image_bytes: int,
) -> None:
    """Log one inference to MLflow. Silently no-ops on any failure or if disabled."""
    settings = get_settings()
    if not settings.enable_inference_tracking:
        return
    try:
        with safe_run(settings.mlflow_inference_experiment, run_name=f"predict-{model_key}") as mlf:
            if mlf is None:
                return
            mlf.log_param("model_key", model_key)
            mlf.log_param("predicted_class", predicted_class)
            mlf.log_param("gradcam_available", gradcam_available)
            mlf.log_metric("confidence", float(confidence))
            mlf.log_metric("inference_time_ms", float(inference_time_ms))
            mlf.log_metric("image_bytes", int(image_bytes))
    except Exception as exc:  # noqa: BLE001 — never break prediction
        logger.warning("Inference tracking failed (ignored): %s", exc)
