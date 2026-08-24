# MLflow

MLflow provides experiment tracking + model comparison for GrainSense. It is
**best-effort**: if MLflow is unavailable, prediction and all API endpoints keep
working (tracking simply no-ops).

## Two experiments

- **`grain-classification`** — one run per model with the notebook-derived
  metrics (accuracy, precision, recall, F1, Kappa, MCC, size, params, latency),
  identity/source params (backbone, attention, HF repo + filename, Grad-CAM
  layer), and the confusion-matrix image artifact. Populated by
  `backend/scripts/run_mlflow_comparison.py`.
- **`grain-inference`** — optional per-prediction runs (model, predicted class,
  confidence, inference time, image size). No uploaded images or user data are
  logged. Toggle with `ENABLE_INFERENCE_TRACKING`.

## Model registration approach

Model **weights are NOT duplicated into MLflow** — the five checkpoints are large
(the Xception one is ~218 MB) and already hosted on Hugging Face. Instead each run
logs the HF repo + filename + metadata, which is the practical way to track large,
externally-hosted artifacts without storing hundreds of MB per run.

## Running

Local file store (default — writes `./mlruns` wherever the script is run):

```bash
cd backend
uv run --python venv python -m scripts.run_mlflow_comparison
uv run --python venv mlflow ui        # http://localhost:5000
```

Server (used by docker-compose): set `MLFLOW_TRACKING_URI=http://localhost:5000`
(or `http://mlflow:5000` inside compose) in `backend/.env`.

## Not available in the source notebook

Test-set loss and training/validation curves were never saved during training, so
they are not logged (reported as "Not available in the source notebook") rather
than fabricated.
