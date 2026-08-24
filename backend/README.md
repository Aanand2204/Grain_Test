# GrainSense Backend (FastAPI)

REST API that owns all ML: model registry, Hugging Face model loading, exact
notebook preprocessing, prediction, Grad-CAM, evaluation/comparison, and
best-effort MLflow tracking. The frontend never loads TensorFlow — it only
calls these endpoints.

## Layout

```
app/
├── main.py               # FastAPI app: CORS, static mount, routers, handlers
├── core/                 # config (env), logging, exceptions
├── models/               # custom_layers (attention), model_registry, model_loader (HF)
├── ml/                   # preprocessing, prediction, gradcam, evaluation, model_comparison
├── tracking/             # MLflow: tracking, experiments, inference_tracking
│                         #   (named 'tracking' not 'mlflow' to avoid shadowing the library)
├── schemas/              # Pydantic request/response models
├── utils/                # image / file helpers
└── static/               # confusion-matrix + comparison PNGs (from the notebook)
scripts/
├── run_mlflow_comparison.py   # log all 5 models to MLflow + print ranking
└── validate_models.py         # per-model load/predict/Grad-CAM PASS-FAIL report
tests/                    # pytest suite
```

## Setup

```bash
cd backend
uv venv --python 3.12 venv          # or: python -m venv venv
uv pip install -r requirements.txt --python venv
cp ../.env.example .env             # then set HF_TOKEN (optional for the public repo)
```

## Run

```bash
uv run --python venv uvicorn app.main:app --reload --port 8000
# docs:  http://localhost:8000/docs
```

## Endpoints (all under /api)

| Method | Path | Description |
|---|---|---|
| GET  | `/api/health` | Liveness + version |
| GET  | `/api/models` | Model registry + load status |
| GET  | `/api/dataset` | Dataset facts (from notebook) |
| GET  | `/api/evaluation` | Per-model metrics + classification reports |
| GET  | `/api/model-comparison` | Comparison table + leaders + composite ranking |
| POST | `/api/predict` | `multipart/form-data`: `file`, `model_key`, `include_gradcam` |
| GET  | `/api/static/{png}` | Confusion-matrix / comparison images |

`POST /api/predict` returns predicted class, confidence, all class probabilities,
top-3, inference time, a base64 preview of the preprocessed image, and (when
requested) a base64 Grad-CAM heatmap + overlay.

## Testing

```bash
uv run --python venv pytest                       # unit + one real-model E2E
uv run --python venv python -m scripts.validate_models         # all 5 models PASS/FAIL
uv run --python venv python -m scripts.run_mlflow_comparison   # MLflow runs + ranking
```

## Notes / decisions

- **Models on Hugging Face**: all five checkpoints live in the public repo
  `vaidehibh/grain_classifier`; downloaded lazily on first use and cached in
  `.model_cache/`. The HF token stays server-side only.
- **`safe_mode=False`** is required: the LE-CBAM / MSCA-CBAM checkpoints contain
  `Lambda` layers referencing the Keras backend `K`, re-injected into `__main__`
  in `custom_layers.py`. Removing either breaks deserialization.
- **Grad-CAM layer**: pinned per model to the backbone's final conv
  (`Conv_1` for MobileNetV2, `block14_sepconv2_act` for Xception) because the
  attention blocks append 1-channel spatial convs that make poor heatmaps;
  automatic discovery is the fallback.
- **MLflow is best-effort**: prediction never fails if MLflow is down. Loss and
  training/validation curves are reported as "Not available in the source
  notebook" — they were never saved during training.
