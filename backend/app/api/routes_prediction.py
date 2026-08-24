"""Prediction endpoint: image + model_key -> prediction (+ optional Grad-CAM)."""

from fastapi import APIRouter, File, Form, UploadFile

from app.core.config import get_settings
from app.ml.gradcam import generate_gradcam
from app.ml.prediction import run_prediction
from app.ml.preprocessing import preprocess_image, validate_image
from app.models.model_loader import get_model
from app.schemas.prediction import GradCAMResult, PredictionResponse, TopKItem
from app.tracking.inference_tracking import track_prediction
from app.utils.file_utils import check_mime_type
from app.utils.image_utils import pil_to_base64_png

router = APIRouter(tags=["prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify a grain image with a selected model",
    responses={
        404: {"description": "Unknown model"},
        422: {"description": "Invalid or unsupported image"},
        502: {"description": "Model download/loading failed"},
    },
)
async def predict(
    model_key: str = Form(..., description="Model registry key (see GET /api/models)."),
    include_gradcam: bool = Form(True, description="Also compute a Grad-CAM visualization."),
    file: UploadFile = File(..., description="Grain image (jpg/jpeg/png)."),
) -> PredictionResponse:
    """Run the full inference pipeline for one image and one model.

    Flow: validate -> load/cache model (download from HF on first use) ->
    preprocess (exact notebook pipeline) -> predict -> optional Grad-CAM ->
    best-effort MLflow tracking -> JSON response.
    """
    settings = get_settings()

    # 1. Validate upload (MIME + content + size), decode to RGB PIL image.
    check_mime_type(file.content_type)
    raw = await file.read()
    image = validate_image(raw, settings.max_upload_bytes)

    # 2. Load model (raises UnknownModelError / ModelLoadError -> clean JSON).
    model, spec = get_model(model_key)

    # 3. Preprocess exactly as the notebook did.
    display_image, model_input = preprocess_image(image, spec.input_size)

    # 4. Predict.
    outcome = run_prediction(model, model_input, spec.class_names)

    # 5. Grad-CAM (never breaks prediction).
    if include_gradcam:
        gradcam_dict = generate_gradcam(
            model, model_input, display_image, spec.gradcam_layer, outcome.pred_index
        )
    else:
        gradcam_dict = {"available": False, "reason": "Grad-CAM not requested."}

    # 6. Best-effort inference tracking (no image / no PII persisted).
    track_prediction(
        model_key=model_key,
        predicted_class=outcome.predicted_class,
        confidence=outcome.confidence,
        inference_time_ms=outcome.inference_time_ms,
        gradcam_available=gradcam_dict.get("available", False),
        image_bytes=len(raw),
    )

    return PredictionResponse(
        model_key=model_key,
        model_display_name=spec.display_name,
        predicted_class=outcome.predicted_class,
        confidence=outcome.confidence,
        probabilities=outcome.probabilities,
        top_k=[TopKItem(class_name=n, probability=p) for n, p in outcome.top_k],
        inference_time_ms=outcome.inference_time_ms,
        preprocessed_image=pil_to_base64_png(display_image),
        gradcam=GradCAMResult(**gradcam_dict),
    )
