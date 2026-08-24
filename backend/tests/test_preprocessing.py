import io

import numpy as np
import pytest
from PIL import Image

from app.core.exceptions import InvalidImageError
from app.ml.preprocessing import prepare_model_input, preprocess_image, validate_image


def _jpeg_bytes(size=(100, 120)) -> bytes:
    arr = (np.random.rand(size[1], size[0], 3) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def test_validate_image_ok():
    img = validate_image(_jpeg_bytes(), max_bytes=5_000_000)
    assert img.mode == "RGB"


def test_validate_image_empty():
    with pytest.raises(InvalidImageError):
        validate_image(b"", max_bytes=5_000_000)


def test_validate_image_too_large():
    with pytest.raises(InvalidImageError):
        validate_image(_jpeg_bytes(), max_bytes=10)


def test_validate_image_corrupt():
    with pytest.raises(InvalidImageError):
        validate_image(b"not an image", max_bytes=5_000_000)


def test_prepare_model_input_shape_and_range():
    img = validate_image(_jpeg_bytes(), max_bytes=5_000_000)
    batch = prepare_model_input(img, (224, 224))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 1.0  # rescaled to [0,1]


def test_preprocess_returns_display_and_batch():
    img = validate_image(_jpeg_bytes(), max_bytes=5_000_000)
    display, batch = preprocess_image(img, (224, 224))
    assert display.size == (224, 224)
    assert batch.shape == (1, 224, 224, 3)
