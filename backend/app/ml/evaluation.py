"""Static evaluation results for the five shipped models.

Every number here is transcribed from the training notebook's recorded outputs
(Grain_Classifier_2_1.ipynb) — the "GRAND AUDITOR" comparison cell for the
headline metrics, and each model's classification_report for the per-class rows.
Nothing is recomputed at runtime and nothing is invented.

NOT AVAILABLE IN THE SOURCE NOTEBOOK (reported as such, never estimated):
    - test-set loss per model
    - training curves / validation curves
These were not saved by the notebook, so the API returns null / an explicit
"Not available in the source notebook." note rather than fabricated values.
"""

# Single source of truth for the loss-availability note (returned by the
# evaluation and comparison endpoints, and logged by the MLflow script).
LOSS_NOTE = "Test-set loss was not saved in the source notebook."

# key -> headline metrics (from the notebook grand-comparison cell)
HEADLINE_METRICS: dict[str, dict] = {
    "mobilenetv2": {
        "accuracy": 92.65, "precision": 94.0, "recall": 93.0, "f1": 92.0,
        "kappa": 0.9184, "mcc": 0.9204, "loss": None,
        "size_mb": 38.6, "params_m": 2.59, "latency_ms": 3.25,
    },
    "cbam_mobilenetv2": {
        "accuracy": 93.89, "precision": 95.0, "recall": 94.0, "f1": 94.0,
        "kappa": 0.9322, "mcc": 0.9336, "loss": None,
        "size_mb": 46.5, "params_m": 3.00, "latency_ms": 3.81,
    },
    "lecbam_mobilenetv2": {
        "accuracy": 93.63, "precision": 94.0, "recall": 94.0, "f1": 94.0,
        "kappa": 0.9292, "mcc": 0.9301, "loss": None,
        "size_mb": 38.6, "params_m": 2.59, "latency_ms": 3.26,
    },
    "mscacbam_mobilenetv2": {
        "accuracy": 94.25, "precision": 95.0, "recall": 94.0, "f1": 94.0,
        "kappa": 0.9361, "mcc": 0.9370, "loss": None,
        "size_mb": 38.6, "params_m": 2.59, "latency_ms": 3.24,
    },
    "mscacbam_xception": {
        "accuracy": 93.72, "precision": 94.0, "recall": 94.0, "f1": 93.0,
        "kappa": 0.9302, "mcc": 0.9314, "loss": None,
        "size_mb": 218.2, "params_m": 21.40, "latency_ms": 3.56,
    },
}


def _rows(*rows):
    return [
        {"class_name": n, "precision": p, "recall": r, "f1": f1, "support": s}
        for n, p, r, f1, s in rows
    ]


# key -> per-class classification report (exact rows from each model's notebook output)
CLASSIFICATION_REPORTS: dict[str, dict] = {
    "mobilenetv2": {
        "per_class": _rows(
            ("chaana_dal", 0.93, 1.00, 0.96, 113), ("chole", 0.70, 0.97, 0.81, 113),
            ("harbara", 0.96, 0.93, 0.95, 113), ("masur_dal", 0.98, 1.00, 0.99, 113),
            ("matki", 0.99, 1.00, 1.00, 113), ("moong", 1.00, 1.00, 1.00, 113),
            ("peanut", 0.95, 0.56, 0.70, 113), ("rice", 0.88, 1.00, 0.93, 113),
            ("tur_dal", 0.99, 0.99, 0.99, 113), ("wheat", 1.00, 0.81, 0.90, 113),
        ),
        "macro_avg": {"precision": 0.94, "recall": 0.93, "f1": 0.92},
        "weighted_avg": {"precision": 0.94, "recall": 0.93, "f1": 0.92},
    },
    "cbam_mobilenetv2": {
        "per_class": _rows(
            ("chaana_dal", 0.97, 1.00, 0.98, 113), ("chole", 0.71, 0.96, 0.82, 113),
            ("harbara", 0.99, 0.91, 0.95, 113), ("masur_dal", 1.00, 1.00, 1.00, 113),
            ("matki", 1.00, 1.00, 1.00, 113), ("moong", 1.00, 1.00, 1.00, 113),
            ("peanut", 0.96, 0.64, 0.77, 113), ("rice", 0.89, 1.00, 0.94, 113),
            ("tur_dal", 0.98, 1.00, 0.99, 113), ("wheat", 1.00, 0.88, 0.93, 113),
        ),
        "macro_avg": {"precision": 0.95, "recall": 0.94, "f1": 0.94},
        "weighted_avg": {"precision": 0.95, "recall": 0.94, "f1": 0.94},
    },
    "lecbam_mobilenetv2": {
        "per_class": _rows(
            ("chaana_dal", 0.97, 1.00, 0.98, 113), ("chole", 0.71, 0.91, 0.80, 113),
            ("harbara", 1.00, 0.92, 0.96, 113), ("masur_dal", 0.98, 1.00, 0.99, 113),
            ("matki", 0.99, 1.00, 1.00, 113), ("moong", 1.00, 1.00, 1.00, 113),
            ("peanut", 0.88, 0.65, 0.75, 113), ("rice", 0.90, 1.00, 0.95, 113),
            ("tur_dal", 0.99, 0.98, 0.99, 113), ("wheat", 1.00, 0.89, 0.94, 113),
        ),
        "macro_avg": {"precision": 0.94, "recall": 0.94, "f1": 0.94},
        "weighted_avg": {"precision": 0.94, "recall": 0.94, "f1": 0.94},
    },
    "mscacbam_mobilenetv2": {
        "per_class": _rows(
            ("chaana_dal", 0.93, 1.00, 0.96, 113), ("chole", 0.74, 0.93, 0.83, 113),
            ("harbara", 1.00, 0.96, 0.98, 113), ("masur_dal", 1.00, 1.00, 1.00, 113),
            ("matki", 0.99, 1.00, 1.00, 113), ("moong", 1.00, 1.00, 1.00, 113),
            ("peanut", 0.90, 0.62, 0.73, 113), ("rice", 0.92, 1.00, 0.96, 113),
            ("tur_dal", 0.99, 1.00, 1.00, 113), ("wheat", 1.00, 0.91, 0.95, 113),
        ),
        "macro_avg": {"precision": 0.95, "recall": 0.94, "f1": 0.94},
        "weighted_avg": {"precision": 0.95, "recall": 0.94, "f1": 0.94},
    },
    "mscacbam_xception": {
        "per_class": _rows(
            ("chaana_dal", 0.93, 1.00, 0.96, 113), ("chole", 0.78, 0.96, 0.86, 113),
            ("harbara", 0.94, 0.95, 0.94, 113), ("masur_dal", 0.98, 1.00, 0.99, 113),
            ("matki", 0.93, 1.00, 0.96, 113), ("moong", 1.00, 1.00, 1.00, 113),
            ("peanut", 0.99, 0.61, 0.75, 113), ("rice", 0.96, 1.00, 0.98, 113),
            ("tur_dal", 0.94, 0.99, 0.97, 113), ("wheat", 1.00, 0.87, 0.93, 113),
        ),
        "macro_avg": {"precision": 0.94, "recall": 0.94, "f1": 0.93},
        "weighted_avg": {"precision": 0.94, "recall": 0.94, "f1": 0.93},
    },
}

# Dataset facts (from the notebook data pipeline)
DATASET_INFO = {
    "name": "GrainSense grain & pulse image dataset",
    "num_classes": 10,
    "class_names": [
        "chaana_dal", "chole", "harbara", "masur_dal", "matki",
        "moong", "peanut", "rice", "tur_dal", "wheat",
    ],
    "image_resolution": "224x224 px, RGB",
    "total_images": 7500,
    "splits": {"train": 5250, "validation": 1120, "test": 1130},
    "images_per_class_train": 525,
    "preprocessing": [
        "Resize to 224x224 (bilinear) via image_dataset_from_directory",
        "Rescale pixel values [0,255] -> [0,1] with Rescaling(1./255)",
        "Batch size 64, prefetch with tf.data.AUTOTUNE",
    ],
    "augmentation": [
        "No augmentation layers applied — pipeline only resizes and rescales.",
        "Class imbalance handled via class weights (all 10 came out to 1.0 -> balanced).",
    ],
    "source_note": (
        "Directory-per-class images split into TRAIN / VALIDATION / TEST. The raw "
        "images are not bundled; the trained checkpoints are hosted on Hugging Face."
    ),
}
