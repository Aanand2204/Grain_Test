"""Prediction endpoint tests.

Includes error-path tests (no network) and one real end-to-end prediction that
downloads the smallest model (best_MobileNetV2, ~38 MB) from Hugging Face. The
full five-model validation is done by scripts/validate_models.py, which prints
the per-model PASS/FAIL report required by the spec.
"""


def test_predict_unknown_model(client, sample_image_bytes):
    resp = client.post(
        "/api/predict",
        data={"model_key": "does_not_exist", "include_gradcam": "false"},
        files={"file": ("x.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 404
    assert resp.json()["error"] == "Unknown model"


def test_predict_bad_mime(client, sample_image_bytes):
    resp = client.post(
        "/api/predict",
        data={"model_key": "mobilenetv2", "include_gradcam": "false"},
        files={"file": ("x.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 422


def test_predict_corrupt_image(client):
    resp = client.post(
        "/api/predict",
        data={"model_key": "mobilenetv2", "include_gradcam": "false"},
        files={"file": ("x.jpg", b"not-an-image", "image/jpeg")},
    )
    assert resp.status_code == 422


def test_predict_real_model_no_gradcam(client, sample_image_bytes):
    """Real end-to-end prediction (downloads MobileNetV2 on first run)."""
    resp = client.post(
        "/api/predict",
        data={"model_key": "mobilenetv2", "include_gradcam": "false"},
        files={"file": ("grain.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model_key"] == "mobilenetv2"
    assert body["predicted_class"] in body["probabilities"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3
    assert len(body["top_k"]) == 3
    assert body["preprocessed_image"].startswith("data:image/png;base64,")
