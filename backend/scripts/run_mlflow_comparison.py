"""Log the five models' notebook-derived evaluation into MLflow for comparison.

Run from the backend/ directory:  python -m scripts.run_mlflow_comparison

Does NOT retrain or duplicate model weights — it logs one run per model with
parameters (identity + HF source), metrics (accuracy/precision/recall/F1/Kappa/
MCC/size/params/latency) and the confusion-matrix artifact, then prints the
best model by the composite ranking. See app/tracking/experiments.py.
"""

import sys
from pathlib import Path

# Allow running as a plain script (add backend/ to path).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import get_logger  # noqa: E402
from app.ml.model_comparison import build_comparison  # noqa: E402
from app.tracking.experiments import log_all_models  # noqa: E402

logger = get_logger("mlflow_comparison")


def main() -> None:
    result = log_all_models()
    if result["status"] == "skipped":
        logger.warning("MLflow logging skipped: %s", result["reason"])
    else:
        logger.info("Logged models to experiment '%s': %s", result["experiment"], result["models_logged"])

    comparison = build_comparison()
    best_key = comparison["leaders"]["best_overall"]
    best = next(m for m in comparison["models"] if m["key"] == best_key)
    print("\n=== Model comparison (composite = mean(accuracy_fraction, MCC)) ===")
    for m in comparison["models"]:
        print(
            f"  #{m['rank']} {m['display_name']:<26} "
            f"acc={m['accuracy']:.2f}%  f1={m['f1']:.1f}  mcc={m['mcc']:.4f}  "
            f"score={m['composite_score']:.4f}"
        )
    print(f"\nBest overall: {best['display_name']} (score {best['composite_score']:.4f})")
    print(f"Loss note: {comparison['loss_note']}")


if __name__ == "__main__":
    main()
