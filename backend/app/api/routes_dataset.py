"""Dataset information endpoint."""

from fastapi import APIRouter

from app.ml.evaluation import DATASET_INFO
from app.schemas.evaluation import DatasetResponse

router = APIRouter(tags=["dataset"])


@router.get("/dataset", response_model=DatasetResponse, summary="Dataset information")
def get_dataset() -> DatasetResponse:
    """Return static dataset facts extracted from the training notebook."""
    return DatasetResponse(**DATASET_INFO)
