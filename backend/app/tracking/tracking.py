"""MLflow connection helpers.

NOTE: this package is named `tracking` (not `mlflow`) on purpose — a package
named `app.mlflow` risks shadowing the real `mlflow` library and is a common
source of confusing import bugs. All MLflow usage is best-effort: if MLflow is
misconfigured or unavailable, these helpers degrade gracefully and never raise
into the request path.
"""

from contextlib import contextmanager

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def _configure() -> "object | None":
    """Import mlflow and point it at the configured tracking URI. Returns module or None."""
    try:
        import mlflow
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow not importable; tracking disabled: %s", exc)
        return None

    settings = get_settings()
    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return mlflow


def get_mlflow():
    """Return a configured mlflow module, or None if unavailable."""
    return _configure()


@contextmanager
def safe_run(experiment_name: str, run_name: str | None = None):
    """Context manager yielding (mlflow_module | None). Never raises on MLflow errors.

    Usage:
        with safe_run("grain-inference", "predict") as mlf:
            if mlf: mlf.log_metric(...)
    """
    mlf = get_mlflow()
    if mlf is None:
        yield None
        return

    run = None
    try:
        mlf.set_experiment(experiment_name)
        run = mlf.start_run(run_name=run_name)
        yield mlf
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow run failed (ignored): %s", exc)
        yield None
    finally:
        if run is not None:
            try:
                mlf.end_run()
            except Exception:  # noqa: BLE001
                pass
