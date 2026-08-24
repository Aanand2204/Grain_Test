"""Schemas for dataset, evaluation and comparison endpoints."""

from typing import Any

from pydantic import BaseModel, Field


class DatasetResponse(BaseModel):
    name: str
    num_classes: int
    class_names: list[str]
    image_resolution: str
    total_images: int
    splits: dict[str, int]
    images_per_class_train: int
    preprocessing: list[str]
    augmentation: list[str]
    source_note: str


class PerClassRow(BaseModel):
    class_name: str
    precision: float
    recall: float
    f1: float
    support: int


class ModelEvaluation(BaseModel):
    key: str
    display_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    kappa: float
    mcc: float
    loss: float | None = Field(None, description="null = not available in the source notebook.")
    size_mb: float
    params_m: float
    latency_ms: float
    per_class: list[PerClassRow]
    macro_avg: dict[str, float]
    weighted_avg: dict[str, float]
    confusion_matrix_url: str


class EvaluationResponse(BaseModel):
    models: list[ModelEvaluation]
    loss_note: str


class ComparisonResponse(BaseModel):
    models: list[dict[str, Any]]
    leaders: dict[str, str]
    ranking_method: str
    ranking_metrics: list[str]
    loss_note: str
