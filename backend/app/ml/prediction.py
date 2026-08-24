"""Core inference — pure functions, no web/UI/MLflow coupling."""

import time
from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from app.core.exceptions import PredictionError


@dataclass
class PredictionOutcome:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    top_k: list[tuple[str, float]]
    pred_index: int
    inference_time_ms: float


def run_prediction(
    model: tf.keras.Model,
    model_input: np.ndarray,
    class_names: list[str],
    top_k: int = 3,
) -> PredictionOutcome:
    """Run a forward pass and package the result. Raises PredictionError on failure."""
    try:
        start = time.perf_counter()
        raw = model.predict(model_input, verbose=0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except Exception as exc:  # noqa: BLE001
        raise PredictionError(f"Model forward pass failed: {exc}") from exc

    probs = np.asarray(raw[0], dtype=float)
    if probs.shape[0] != len(class_names):
        raise PredictionError(
            f"Model produced {probs.shape[0]} outputs but {len(class_names)} classes are configured."
        )

    probabilities = {name: float(p) for name, p in zip(class_names, probs)}
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    pred_index = int(np.argmax(probs))

    return PredictionOutcome(
        predicted_class=ranked[0][0],
        confidence=ranked[0][1],
        probabilities=probabilities,
        top_k=ranked[: max(1, top_k)],
        pred_index=pred_index,
        inference_time_ms=round(elapsed_ms, 2),
    )
