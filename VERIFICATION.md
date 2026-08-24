# GrainSense — Verification Report

Actual results from running the project in the authoring environment
(Windows, Python 3.12, Node 22, no Docker). Nothing below is marked PASS unless
it was actually executed and observed.

## Environment

| Item | Value |
|---|---|
| Backend Python | 3.12 (uv venv), TensorFlow 2.21.0 |
| Frontend | Node 22.20, Vite 5.4, TypeScript 5.5 |
| Models | 5 real checkpoints from `vaidehibh/grain_classifier` (Hugging Face, public) |
| Docker | **not installed** in this environment → Docker steps written but not build-verified |

## Commands run

```bash
# Backend
cd backend && uv run --python venv pytest                       # 20 passed
cd backend && uv run --python venv python -m scripts.validate_models      # ALL PASS
cd backend && uv run --python venv python -m scripts.run_mlflow_comparison # 5 runs logged
cd backend && uv run --python venv uvicorn app.main:app --port 8000        # live endpoints hit
# Frontend
cd frontend && npm run build                                    # built, no TS errors
# End-to-end: Playwright drove all pages + a real prediction with Grad-CAM
```

## Component report

| Component | Status | Result |
|---|---|---|
| Frontend build (`npm run build`) | **PASS** | tsc + vite, 853 modules, 0 TS errors (only a non-blocking chunk-size note) |
| Backend startup (uvicorn) | **PASS** | boots, `/docs` served |
| Health API `/api/health` | **PASS** | `{"status":"ok","version":"1.0.0"}` |
| Models API `/api/models` | **PASS** | 5 models, 10 classes |
| Dataset API `/api/dataset` | **PASS** | 10 classes, splits 5250/1120/1130 |
| Evaluation API `/api/evaluation` | **PASS** | 5 models, per-class reports, loss=null (unavailable) |
| Model-comparison API `/api/model-comparison` | **PASS** | ranked; best = MSCA-CBAM+MobileNetV2 (0.9398) |
| Predict API `/api/predict` (+Grad-CAM) | **PASS** | class + confidence + top-3 + base64 heatmap/overlay |
| Model registry | **PASS** | 5 entries, fields validated by tests |
| Model 1 — MobileNetV2 (Baseline): load / predict / Grad-CAM | **PASS / PASS / PASS** | Grad-CAM layer `Conv_1` |
| Model 2 — CBAM + MobileNetV2: load / predict / Grad-CAM | **PASS / PASS / PASS** | Grad-CAM layer `Conv_1` |
| Model 3 — LE-CBAM + MobileNetV2: load / predict / Grad-CAM | **PASS / PASS / PASS** | Grad-CAM layer `Conv_1` |
| Model 4 — MSCA-CBAM + MobileNetV2: load / predict / Grad-CAM | **PASS / PASS / PASS** | Grad-CAM layer `Conv_1` |
| Model 5 — MSCA-CBAM + Xception: load / predict / Grad-CAM | **PASS / PASS / PASS** | Grad-CAM layer `block14_sepconv2_act` |
| Preprocessing (exact notebook pipeline) | **PASS** | 224×224, /255, shape (1,224,224,3), range [0,1] |
| Backend tests (pytest) | **PASS** | 20 passed |
| MLflow experiment logging | **PASS** | 5 runs in `grain-classification`, ranking printed |
| MLflow model comparison | **PASS** | composite = mean(accuracy_fraction, MCC); best = MSCA-CBAM+MobileNetV2 |
| End-to-end (browser: Dashboard/Dataset/Evaluation/Prediction) | **PASS** | all pages render; real prediction (Peanut 87.17%) + Grad-CAM heatmap+overlay; 0 console errors |
| Error handling (unknown model / bad MIME / corrupt image) | **PASS** | 404 / 422 / 422 with clean JSON |
| Docker build | **NOT TESTED** | Docker not installed in this environment; files written per standard practice |

## Notes

- First prediction per model is slow (~3–5 s) due to TF graph tracing/XLA and a
  one-time HF download; cached thereafter.
- Grad-CAM on random-noise test images can occasionally yield an all-zero heatmap
  (correctly reported `available:false`); on real grain images it produces a
  heatmap as shown in the E2E run.
- "Loss" and training/validation curves are intentionally absent — not saved in
  the source notebook.
