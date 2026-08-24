# GrainSense — End-to-End Grain Classification Platform

A production-style, full-stack ML application that classifies grain & pulse
images into **10 classes** using five attention-augmented CNN models
(MobileNetV2 / Xception with CBAM, LE-CBAM, MSCA-CBAM). It grew from a training
notebook → a Streamlit app → this monorepo with a clean separation of concerns:
a **React frontend**, a **FastAPI backend** that owns all ML, **Grad-CAM**
explainability, and **MLflow** tracking/comparison.

> The training notebook (`Grain_Classifier_2_1.ipynb`) is the source of truth for
> preprocessing, class names, model behavior and evaluation metrics. Nothing on
> these pages is invented; anything the notebook didn't record (e.g. test-set
> loss, training curves) is shown as **"Not available in the source notebook."**

---

## Architecture

```
                    ┌─────────────────────────────┐
  Browser  ◄──────► │  Frontend (React/Vite/TS)   │   never loads TensorFlow,
                    │  Tailwind + Recharts        │   never sees the HF token
                    └──────────────┬──────────────┘
                                   │ REST (JSON + base64 images)
                    ┌──────────────▼──────────────┐
                    │  Backend (FastAPI)          │
                    │  ├─ model_registry          │   HF token stays here
                    │  ├─ model_loader (HF Hub)   │   lazy + cached
                    │  ├─ preprocessing (exact)   │
                    │  ├─ prediction              │
                    │  ├─ gradcam                 │
                    │  ├─ evaluation/comparison   │
                    │  └─ tracking (MLflow, opt.) │
                    └───────┬───────────────┬─────┘
                            │               │
                   ┌────────▼──────┐  ┌─────▼──────┐
                   │ Hugging Face  │  │  MLflow    │  best-effort;
                   │ (5 .keras)    │  │  tracking  │  never blocks predict
                   └───────────────┘  └────────────┘
```

**Directory:**

```
grain-classifier/
├── frontend/     # React + Vite + TS + Tailwind + Recharts  (see frontend/README.md)
├── backend/      # FastAPI + TF + HF + MLflow                (see backend/README.md)
├── mlflow/       # MLflow notes + local experiment store     (see mlflow/README.md)
├── docker-compose.yml   # backend + frontend + mlflow (written, unverified)
├── Makefile
├── .env.example
└── README.md
```

---

## The five models

All hosted in the public Hugging Face repo **`vaidehibh/grain_classifier`**,
downloaded lazily on first use and cached server-side. Metrics are from the
notebook's grand-comparison cell (composite score = mean(accuracy-fraction, MCC)):

| Rank | Model | Acc % | F1 % | Kappa | MCC | Size | Params | Grad-CAM layer |
|---|---|---|---|---|---|---|---|---|
| 1 | MSCA-CBAM + MobileNetV2 | 94.25 | 94 | 0.9361 | 0.9370 | 38.6 MB | 2.59 M | `Conv_1` |
| 2 | CBAM + MobileNetV2 | 93.89 | 94 | 0.9322 | 0.9336 | 46.5 MB | 3.00 M | `Conv_1` |
| 3 | MSCA-CBAM + Xception | 93.72 | 93 | 0.9302 | 0.9314 | 218.2 MB | 21.40 M | `block14_sepconv2_act` |
| 4 | LE-CBAM + MobileNetV2 | 93.63 | 94 | 0.9292 | 0.9301 | 38.6 MB | 2.59 M | `Conv_1` |
| 5 | MobileNetV2 (Baseline) | 92.65 | 92 | 0.9184 | 0.9204 | 38.6 MB | 2.59 M | `Conv_1` |

10 classes: `chaana_dal, chole, harbara, masur_dal, matki, moong, peanut, rice, tur_dal, wheat`.
Input 224×224 RGB, rescaled to [0,1], no inference-time augmentation.

---

## Quick start (local)

Prerequisites: **Python 3.10–3.12** (TensorFlow), **Node 18+**, and
[`uv`](https://docs.astral.sh/uv/) (or plain `venv`/`pip`).

### 1. Backend

```bash
cd backend
uv venv --python 3.12 venv
uv pip install -r requirements.txt --python venv
cp ../.env.example .env         # set HF_TOKEN if you want (optional for the public repo)
uv run --python venv uvicorn app.main:app --reload --port 8000
# API + docs: http://localhost:8000/docs
```

### 2. Frontend (new terminal)

```bash
cd frontend
npm install
npm run dev                     # http://localhost:5173
```

### 3. (Optional) MLflow

```bash
cd backend
uv run --python venv python -m scripts.run_mlflow_comparison   # log 5 models + ranking
uv run --python venv mlflow ui                                 # http://localhost:5000
```

> **PowerShell users:** `make` and the `cd x && y` one-liners assume a POSIX shell.
> On PowerShell run the commands separately, e.g. `cd backend; uv run --python venv uvicorn app.main:app --port 8000`.

---

## API

Interactive docs at `/docs` (Swagger) and `/redoc`. All routes under `/api`:

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness + version |
| GET | `/api/models` | Model registry + metadata + load status |
| GET | `/api/dataset` | Dataset facts |
| GET | `/api/evaluation` | Per-model metrics + classification reports |
| GET | `/api/model-comparison` | Comparison table + leaders + composite ranking |
| POST | `/api/predict` | `file` + `model_key` + `include_gradcam` → prediction (+Grad-CAM) |
| GET | `/api/static/{png}` | Confusion-matrix / comparison images |

`POST /api/predict` (multipart form) returns predicted class, confidence, all
class probabilities, top-3, inference time, a base64 preview of the preprocessed
input, and (when requested) base64 Grad-CAM heatmap + overlay.

---

## Grad-CAM

Standard Grad-CAM (forward pass → conv feature maps → gradients of the predicted
class → GAP-weighted, ReLU'd, normalized heatmap → jet colormap → overlay),
adapted for these models:

- **Layer selection**: the CBAM/MSCA blocks append 1-channel spatial-attention
  convs after the backbone, which make useless heatmaps. So the registry pins the
  backbone's final multi-channel conv (`Conv_1` for MobileNetV2,
  `block14_sepconv2_act` for Xception); `find_last_conv_layer()` is the fallback.
- **Never crashes prediction**: any Grad-CAM failure (None gradients, all-zero
  heatmap, bad layer, multi-output, etc.) returns
  `{"available": false, "reason": ...}` while the prediction still succeeds.
- Output is frontend-friendly base64 PNGs, never raw arrays or file paths.

---

## MLflow

See [mlflow/README.md](mlflow/README.md). Two experiments (`grain-classification`,
`grain-inference`); model weights are **not** duplicated into MLflow (HF repo +
filename are logged instead); tracking is best-effort and never blocks the API.

---

## Testing

```bash
# Backend unit + integration (incl. one real-model E2E prediction + Grad-CAM)
cd backend && uv run --python venv pytest

# Per-model PASS/FAIL report (all 5 real models: load/predict/Grad-CAM)
uv run --python venv python -m scripts.validate_models

# Frontend typecheck + build
cd frontend && npm run build
```

See [VERIFICATION.md](VERIFICATION.md) for the actual test-run results.

---

## Docker

> **Written but not build-verified** — the authoring environment had no Docker.
> The Dockerfiles/compose follow standard practice; verify on a machine with Docker.

```bash
docker compose up --build
# frontend  http://localhost:5173
# backend   http://localhost:8000/docs
# mlflow    http://localhost:5000
```

---

## Security

- HF token is backend-only (env var); never shipped to the browser.
- Uploads validated by MIME type + real image decode + size limit; images are not
  persisted.
- User-supplied model names are checked against the registry (no arbitrary paths).
- Errors return clean JSON; stack traces are logged server-side only.
- `.env` is gitignored — never commit real tokens.

---

## Notable design decisions / deviations

- **`app/tracking/` instead of `app/mlflow/`** — a package named `mlflow` risks
  shadowing the real library; renamed to avoid the import footgun.
- **`safe_mode=False`** on model load is required (Lambda layers referencing the
  Keras backend `K`, re-injected into `__main__` in `custom_layers.py`). Removing
  either breaks deserialization of the LE-CBAM / MSCA-CBAM checkpoints.
- **Loss / training curves** are reported as unavailable — not saved by the
  notebook, and not fabricated.

## Troubleshooting

- **First prediction is slow (~3–5 s)**: TensorFlow graph tracing/XLA on first
  call; subsequent predictions are fast. Model download also happens once.
- **CORS errors**: ensure `CORS_ORIGINS` in `backend/.env` includes the frontend
  origin (`http://localhost:5173`).
- **`mlflow` import shadowed**: never add an `app/mlflow/` package.
- **TensorFlow won't install**: use Python 3.10–3.12 (not 3.13+).
