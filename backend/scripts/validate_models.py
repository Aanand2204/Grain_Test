"""Validate ALL five real models end-to-end and print a PASS/FAIL report.

Run from backend/:  python -m scripts.validate_models

For each model: download+load -> preprocess a test image -> predict -> Grad-CAM,
reporting PASS/FAIL per stage. This is the spec-required per-model validation.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.gradcam import generate_gradcam  # noqa: E402
from app.ml.prediction import run_prediction  # noqa: E402
from app.ml.preprocessing import preprocess_image  # noqa: E402
from app.models.model_loader import get_model  # noqa: E402
from app.models.model_registry import MODEL_REGISTRY  # noqa: E402


def _test_image() -> Image.Image:
    return Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))


def validate_one(key: str) -> dict:
    report = {"model": key, "loaded": False, "preprocess": False, "predict": False, "gradcam": False, "note": ""}
    try:
        model, spec = get_model(key)
        report["loaded"] = True
    except Exception as exc:  # noqa: BLE001
        report["note"] = f"load: {exc}"
        return report

    try:
        display, batch = preprocess_image(_test_image(), spec.input_size)
        report["preprocess"] = batch.shape == (1, spec.input_size[0], spec.input_size[1], 3)
    except Exception as exc:  # noqa: BLE001
        report["note"] = f"preprocess: {exc}"
        return report

    try:
        outcome = run_prediction(model, batch, spec.class_names)
        report["predict"] = outcome.predicted_class in spec.class_names
        report["predicted_class"] = outcome.predicted_class
        report["confidence"] = round(outcome.confidence, 4)
    except Exception as exc:  # noqa: BLE001
        report["note"] = f"predict: {exc}"
        return report

    try:
        gc = generate_gradcam(model, batch, display, spec.gradcam_layer, outcome.pred_index)
        report["gradcam"] = bool(gc.get("available"))
        report["gradcam_layer"] = gc.get("layer") or gc.get("reason")
    except Exception as exc:  # noqa: BLE001
        report["note"] = f"gradcam: {exc}"
    return report


def main() -> int:
    print("\n" + "=" * 78)
    print("  FIVE-MODEL VALIDATION REPORT")
    print("=" * 78)
    all_ok = True
    for key in MODEL_REGISTRY:
        r = validate_one(key)
        ok = r["loaded"] and r["preprocess"] and r["predict"] and r["gradcam"]
        all_ok = all_ok and ok
        print(f"\nModel: {key}")
        print(f"  Loaded:      {'YES' if r['loaded'] else 'NO'}")
        print(f"  Preprocess:  {'PASS' if r['preprocess'] else 'FAIL'}")
        print(f"  Prediction:  {'PASS' if r['predict'] else 'FAIL'}"
              + (f"  ({r.get('predicted_class')} @ {r.get('confidence')})" if r.get('predict') else ""))
        print(f"  Grad-CAM:    {'PASS' if r['gradcam'] else 'FAIL'}"
              + (f"  (layer={r.get('gradcam_layer')})" if r.get('gradcam') else ""))
        if r["note"]:
            print(f"  Note: {r['note']}")
    print("\n" + "=" * 78)
    print(f"  OVERALL: {'ALL PASS' if all_ok else 'SOME FAILURES'}")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
