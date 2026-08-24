# GrainSense — common developer commands.
# Windows note: these assume a POSIX shell (Git Bash / WSL). On plain PowerShell,
# run the underlying commands directly (see README).

.PHONY: help backend-install backend-run backend-test validate mlflow-compare frontend-install frontend-dev frontend-build docker-up docker-down

help:
	@echo "backend-install   - create venv + install backend deps (uv)"
	@echo "backend-run       - run FastAPI (uvicorn) on :8000"
	@echo "backend-test      - run pytest"
	@echo "validate          - per-model load/predict/Grad-CAM PASS-FAIL report"
	@echo "mlflow-compare    - log all 5 models to MLflow + print ranking"
	@echo "frontend-install  - npm install"
	@echo "frontend-dev      - Vite dev server on :5173"
	@echo "frontend-build    - typecheck + production build"
	@echo "docker-up/down    - docker compose up --build / down"

backend-install:
	cd backend && uv venv --python 3.12 venv && uv pip install -r requirements.txt --python venv

backend-run:
	cd backend && uv run --python venv uvicorn app.main:app --reload --port 8000

backend-test:
	cd backend && uv run --python venv pytest

validate:
	cd backend && uv run --python venv python -m scripts.validate_models

mlflow-compare:
	cd backend && uv run --python venv python -m scripts.run_mlflow_comparison

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

docker-up:
	docker compose up --build

docker-down:
	docker compose down
