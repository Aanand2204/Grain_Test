"""Schemas for model metadata endpoints."""

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    key: str = Field(..., description="URL-safe model identifier used by the prediction API.")
    display_name: str = Field(..., description="Human-readable model name.")
    backbone: str = Field(..., description="CNN backbone architecture.")
    attention: str = Field(..., description="Attention mechanism (or 'none').")
    input_size: list[int] = Field(..., description="Model input [height, width].")
    num_classes: int = Field(..., description="Number of output classes.")
    gradcam_layer: str = Field(..., description="Preferred Grad-CAM target layer.")
    loaded: bool = Field(..., description="Whether the model is currently cached in memory.")


class ModelListResponse(BaseModel):
    models: list[ModelInfo]
    class_names: list[str]
