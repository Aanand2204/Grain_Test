"""Model metadata endpoints."""

from fastapi import APIRouter

from app.models.model_loader import is_loaded
from app.models.model_registry import CLASS_NAMES, MODEL_REGISTRY
from app.schemas.model import ModelInfo, ModelListResponse

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelListResponse, summary="List available models")
def list_models() -> ModelListResponse:
    """Return the model registry (identity + metadata + load status). No weights loaded."""
    models = [
        ModelInfo(
            key=spec.key,
            display_name=spec.display_name,
            backbone=spec.backbone,
            attention=spec.attention,
            input_size=list(spec.input_size),
            num_classes=len(spec.class_names),
            gradcam_layer=spec.gradcam_layer,
            loaded=is_loaded(spec.key),
        )
        for spec in MODEL_REGISTRY.values()
    ]
    return ModelListResponse(models=models, class_names=CLASS_NAMES)
