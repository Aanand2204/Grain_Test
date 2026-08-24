"""Evaluation + model-comparison endpoints (notebook-derived, static)."""

from fastapi import APIRouter

from app.core.config import get_settings
from app.ml.evaluation import CLASSIFICATION_REPORTS, HEADLINE_METRICS, LOSS_NOTE
from app.ml.model_comparison import build_comparison
from app.models.model_registry import MODEL_REGISTRY
from app.schemas.evaluation import ComparisonResponse, EvaluationResponse, ModelEvaluation

router = APIRouter(tags=["evaluation"])


@router.get("/evaluation", response_model=EvaluationResponse, summary="Per-model evaluation")
def get_evaluation() -> EvaluationResponse:
    """Return per-model metrics + classification reports (from the notebook)."""
    settings = get_settings()
    models = []
    for key, spec in MODEL_REGISTRY.items():
        m = HEADLINE_METRICS[key]
        report = CLASSIFICATION_REPORTS[key]
        models.append(
            ModelEvaluation(
                key=key,
                display_name=spec.display_name,
                accuracy=m["accuracy"], precision=m["precision"], recall=m["recall"],
                f1=m["f1"], kappa=m["kappa"], mcc=m["mcc"], loss=m["loss"],
                size_mb=m["size_mb"], params_m=m["params_m"], latency_ms=m["latency_ms"],
                per_class=report["per_class"],
                macro_avg=report["macro_avg"],
                weighted_avg=report["weighted_avg"],
                confusion_matrix_url=settings.static_url(spec.cm_image),
            )
        )
    return EvaluationResponse(models=models, loss_note=LOSS_NOTE)


@router.get("/model-comparison", response_model=ComparisonResponse, summary="Model comparison + ranking")
def get_model_comparison() -> ComparisonResponse:
    """Return the comparison table, per-metric leaders and composite ranking."""
    return ComparisonResponse(**build_comparison())
