"""Schemas for the prediction endpoint."""

from pydantic import BaseModel, Field


class GradCAMResult(BaseModel):
    available: bool = Field(..., description="Whether a Grad-CAM visualization was produced.")
    layer: str | None = Field(None, description="Convolutional layer used for Grad-CAM.")
    heatmap: str | None = Field(None, description="Base64 PNG data URI of the heatmap.")
    overlay: str | None = Field(None, description="Base64 PNG data URI of the overlay.")
    reason: str | None = Field(None, description="Why Grad-CAM was unavailable, if applicable.")


class TopKItem(BaseModel):
    class_name: str
    probability: float


class PredictionResponse(BaseModel):
    model_key: str = Field(..., description="Model used for the prediction.")
    model_display_name: str
    predicted_class: str
    confidence: float = Field(..., description="Probability of the predicted class (0-1).")
    probabilities: dict[str, float] = Field(..., description="Per-class probabilities.")
    top_k: list[TopKItem]
    inference_time_ms: float
    preprocessed_image: str = Field(..., description="Base64 PNG of the resized/normalized input preview.")
    gradcam: GradCAMResult
