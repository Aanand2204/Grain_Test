"""Model comparison + ranking, built from the notebook-derived evaluation data.

Ranking method (explicit, not arbitrary): models are ranked by a composite score
that is the mean of their accuracy (as a fraction) and MCC — two metrics that are
both available for all five models and both robust for multi-class balanced data.
We surface the per-metric leaders separately so the UI can also show
"best accuracy" / "best F1" independently of the composite ranking.
"""

from app.core.config import get_settings
from app.ml.evaluation import HEADLINE_METRICS, LOSS_NOTE
from app.models.model_registry import MODEL_REGISTRY

_RANKING_METRICS = ("accuracy", "mcc")


def _composite_score(metrics: dict) -> float:
    acc_fraction = metrics["accuracy"] / 100.0
    return round((acc_fraction + metrics["mcc"]) / 2.0, 4)


def build_comparison() -> dict:
    """Return comparison rows, per-metric leaders, ranking, and the best model."""
    settings = get_settings()
    rows = []
    for key, spec in MODEL_REGISTRY.items():
        m = HEADLINE_METRICS[key]
        rows.append(
            {
                "key": key,
                "display_name": spec.display_name,
                "backbone": spec.backbone,
                "attention": spec.attention,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "kappa": m["kappa"],
                "mcc": m["mcc"],
                "loss": m["loss"],  # None -> "Not available in the source notebook"
                "size_mb": m["size_mb"],
                "params_m": m["params_m"],
                "latency_ms": m["latency_ms"],
                "composite_score": _composite_score(m),
                "confusion_matrix_url": settings.static_url(spec.cm_image),
            }
        )

    ranked = sorted(rows, key=lambda r: r["composite_score"], reverse=True)
    for i, row in enumerate(ranked, start=1):
        row["rank"] = i

    leaders = {
        "best_accuracy": max(rows, key=lambda r: r["accuracy"])["key"],
        "best_f1": max(rows, key=lambda r: r["f1"])["key"],
        "best_precision": max(rows, key=lambda r: r["precision"])["key"],
        "best_recall": max(rows, key=lambda r: r["recall"])["key"],
        "best_mcc": max(rows, key=lambda r: r["mcc"])["key"],
        "best_overall": ranked[0]["key"],
    }

    return {
        "models": ranked,
        "leaders": leaders,
        "ranking_method": (
            "Composite score = mean(accuracy_fraction, MCC). Ranked descending. "
            "Per-metric leaders are reported separately."
        ),
        "ranking_metrics": list(_RANKING_METRICS),
        "loss_note": LOSS_NOTE,
    }
