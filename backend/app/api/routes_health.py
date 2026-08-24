"""Health check endpoint."""

from fastapi import APIRouter

from app import __version__

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness/health check")
def health() -> dict:
    """Return service status and version. Used for readiness checks."""
    return {"status": "ok", "service": "grain-classifier-backend", "version": __version__}
