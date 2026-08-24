from app.models.model_registry import MODEL_REGISTRY, NUM_CLASSES


def test_registry_has_five_models():
    assert len(MODEL_REGISTRY) == 5


def test_registry_keys_and_fields():
    for key, spec in MODEL_REGISTRY.items():
        assert spec.key == key
        assert spec.filename.endswith(".keras")
        assert spec.backbone in {"MobileNetV2", "Xception"}
        assert len(spec.class_names) == NUM_CLASSES
        assert spec.gradcam_layer


def test_models_endpoint(client):
    resp = client.get("/api/models")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["models"]) == 5
    assert len(body["class_names"]) == NUM_CLASSES
    # 'loaded' reflects the in-process cache; just assert it's a bool for each
    # (listing itself must not force a load, but other tests may have cached one).
    assert all(isinstance(m["loaded"], bool) for m in body["models"])


def test_dataset_endpoint(client):
    resp = client.get("/api/dataset")
    assert resp.status_code == 200
    body = resp.json()
    assert body["num_classes"] == NUM_CLASSES
    assert len(body["class_names"]) == NUM_CLASSES


def test_evaluation_endpoint(client):
    resp = client.get("/api/evaluation")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["models"]) == 5
    # loss is intentionally unavailable in the source notebook
    assert all(m["loss"] is None for m in body["models"])


def test_model_comparison_endpoint(client):
    resp = client.get("/api/model-comparison")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["models"]) == 5
    assert body["models"][0]["rank"] == 1
    assert body["leaders"]["best_overall"] in MODEL_REGISTRY
