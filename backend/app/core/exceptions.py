"""Domain exceptions + FastAPI handlers that return clean JSON (no stack traces)."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

logger = get_logger(__name__)


class GrainSenseError(Exception):
    """Base class for expected, user-facing errors."""

    status_code: int = status.HTTP_400_BAD_REQUEST
    error: str = "Request failed"

    def __init__(self, detail: str = ""):
        self.detail = detail
        super().__init__(detail)


class InvalidImageError(GrainSenseError):
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    error = "Invalid image"


class UnknownModelError(GrainSenseError):
    status_code = status.HTTP_404_NOT_FOUND
    error = "Unknown model"


class ModelLoadError(GrainSenseError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error = "Model loading failed"


class PredictionError(GrainSenseError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error = "Prediction failed"


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers converting our errors (and unexpected ones) to clean JSON."""

    @app.exception_handler(GrainSenseError)
    async def _handle_known(_: Request, exc: GrainSenseError) -> JSONResponse:
        logger.warning("%s: %s", exc.error, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error, "detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Log the real technical detail server-side; never leak it to the client.
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "Internal server error", "detail": "An unexpected error occurred."},
        )
