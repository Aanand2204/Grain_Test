"""FastAPI application entrypoint.

Wires config, logging, CORS, exception handlers, static assets and all API
routers. Keeps zero business logic — everything lives in the api/ and ml/ layers.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api import (
    routes_dataset,
    routes_evaluation,
    routes_health,
    routes_models,
    routes_prediction,
)
from app.core.config import STATIC_DIR, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)
settings = get_settings()

app = FastAPI(
    title="GrainSense API",
    version=__version__,
    description=(
        "Backend for the GrainSense grain-classifier: model registry, exact-notebook "
        "preprocessing, prediction, Grad-CAM explainability, evaluation/comparison, "
        "and best-effort MLflow tracking. Models are hosted on Hugging Face and loaded "
        "lazily; the HF token never leaves the backend."
    ),
)

# CORS — only the configured frontend origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

register_exception_handlers(app)

# Static assets (confusion matrices, comparison charts) served under /api/static.
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount(f"{settings.api_prefix}/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Routers (all under /api).
for module in (
    routes_health,
    routes_models,
    routes_dataset,
    routes_evaluation,
    routes_prediction,
):
    app.include_router(module.router, prefix=settings.api_prefix)


@app.on_event("startup")
def _startup() -> None:
    logger.info("GrainSense API v%s ready. HF repo: %s", __version__, settings.hf_model_repo)
