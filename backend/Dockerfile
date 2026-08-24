# GrainSense backend — FastAPI + TensorFlow.
# NOTE: written but NOT build-verified (no Docker in the authoring environment).
FROM python:3.12-slim

# System deps for pillow / matplotlib / tensorflow runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# Model checkpoints are downloaded from Hugging Face at runtime into this dir.
ENV MODEL_CACHE_DIR=/app/.model_cache
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
