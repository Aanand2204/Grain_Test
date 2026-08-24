"""Grad-CAM tests against a real model (MobileNetV2)."""

import numpy as np
from PIL import Image

from app.ml.gradcam import find_last_conv_layer, generate_gradcam
from app.ml.preprocessing import preprocess_image
from app.ml.prediction import run_prediction
from app.models.model_loader import get_model


def test_find_last_conv_layer_mobilenet():
    model, _ = get_model("mobilenetv2")
    layer = find_last_conv_layer(model)
    assert layer is not None


def test_gradcam_end_to_end():
    model, spec = get_model("mobilenetv2")
    img = Image.fromarray((np.random.rand(160, 160, 3) * 255).astype("uint8"))
    display, batch = preprocess_image(img, spec.input_size)
    outcome = run_prediction(model, batch, spec.class_names)

    result = generate_gradcam(model, batch, display, spec.gradcam_layer, outcome.pred_index)
    assert result["available"] is True, result.get("reason")
    assert result["heatmap"].startswith("data:image/png;base64,")
    assert result["overlay"].startswith("data:image/png;base64,")
    assert result["layer"]


def test_gradcam_bad_layer_falls_back_gracefully():
    """A nonexistent preferred layer must not crash — it falls back to discovery.

    (Grad-CAM may still legitimately be 'unavailable' for a degenerate input that
    yields an all-zero heatmap; the contract we assert is graceful, structured
    handling — never an exception.)
    """
    model, spec = get_model("mobilenetv2")
    img = Image.fromarray((np.random.rand(160, 160, 3) * 255).astype("uint8"))
    display, batch = preprocess_image(img, spec.input_size)
    outcome = run_prediction(model, batch, spec.class_names)
    result = generate_gradcam(model, batch, display, "no_such_layer", outcome.pred_index)
    assert isinstance(result["available"], bool)
    if result["available"]:
        assert result["overlay"].startswith("data:image/png;base64,")
    else:
        assert result["reason"]
