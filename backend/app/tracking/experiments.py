"""MLflow experiment logging for the model-comparison workflow.

Used by scripts/run_mlflow_comparison.py to log one run per model with the
notebook-derived metrics + metadata + confusion-matrix artifact. Model weights
are NOT duplicated into MLflow (they are large and already hosted on Hugging
Face); instead we log the HF repo + filename as metadata, which is the practical
approach for large externally-hosted checkpoints.
"""

from app.core.config import STATIC_DIR, get_settings
from app.core.logging import get_logger
from app.ml.evaluation import CLASSIFICATION_REPORTS, DATASET_INFO, HEADLINE_METRICS
from app.models.model_registry import MODEL_REGISTRY
from app.tracking.tracking import get_mlflow

logger = get_logger(__name__)


def log_all_models() -> dict:
    """Create one MLflow run per model with params, metrics and CM artifact.

    Returns a small summary dict. Best-effort: if MLflow is unavailable it reports
    status "skipped" instead of raising.
    """
    mlf = get_mlflow()
    if mlf is None:
        return {"status": "skipped", "reason": "MLflow unavailable"}

    settings = get_settings()
    mlf.set_experiment(settings.mlflow_experiment)

    logged = []
    for key, spec in MODEL_REGISTRY.items():
        metrics = HEADLINE_METRICS[key]
        report = CLASSIFICATION_REPORTS[key]
        with mlf.start_run(run_name=spec.display_name):
            # Parameters (identity + source metadata; no weight duplication)
            mlf.log_param("model_key", key)
            mlf.log_param("display_name", spec.display_name)
            mlf.log_param("backbone", spec.backbone)
            mlf.log_param("attention", spec.attention)
            mlf.log_param("input_size", f"{spec.input_size[0]}x{spec.input_size[1]}")
            mlf.log_param("num_classes", DATASET_INFO["num_classes"])
            mlf.log_param("hf_repo", settings.hf_model_repo)
            mlf.log_param("hf_filename", spec.filename)
            mlf.log_param("gradcam_layer", spec.gradcam_layer)

            # Metrics (from the notebook; loss omitted — not available)
            mlf.log_metric("accuracy", metrics["accuracy"])
            mlf.log_metric("precision", metrics["precision"])
            mlf.log_metric("recall", metrics["recall"])
            mlf.log_metric("f1", metrics["f1"])
            mlf.log_metric("kappa", metrics["kappa"])
            mlf.log_metric("mcc", metrics["mcc"])
            mlf.log_metric("size_mb", metrics["size_mb"])
            mlf.log_metric("params_m", metrics["params_m"])
            mlf.log_metric("latency_ms", metrics["latency_ms"])
            mlf.log_metric("macro_f1", report["macro_avg"]["f1"])
            mlf.log_metric("weighted_f1", report["weighted_avg"]["f1"])

            # Confusion-matrix artifact (from notebook outputs), if present on disk
            cm_file = STATIC_DIR / spec.cm_image
            if cm_file.exists():
                mlf.log_artifact(str(cm_file), artifact_path="confusion_matrix")

            logged.append(key)

    logger.info("Logged %d models to MLflow experiment '%s'.", len(logged), settings.mlflow_experiment)
    return {"status": "ok", "experiment": settings.mlflow_experiment, "models_logged": logged}
