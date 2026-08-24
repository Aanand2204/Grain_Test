"""Image preprocessing — reproduces the notebook's inference-time pipeline exactly.

The notebook fed models with only two transforms before inference:
    1. resize to 224x224  (tf.keras.utils.image_dataset_from_directory)
    2. rescale [0,255] -> [0,1]  (tf.keras.layers.Rescaling(1./255))
No augmentation is applied at inference. The model graph itself does NOT contain
a rescaling layer, so we must divide by 255 here. This matches the reference
Streamlit implementation byte-for-byte (RGB, bilinear resize, float32 / 255).
"""

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.exceptions import InvalidImageError

RESCALE_FACTOR = 1.0 / 255.0


def validate_image(raw: bytes, max_bytes: int) -> Image.Image:
    """Validate raw upload bytes and return a decoded, EXIF-corrected RGB image.

    Raises InvalidImageError on any problem (empty, too large, corrupt, non-image).
    """
    if not raw:
        raise InvalidImageError("Uploaded file is empty.")
    if len(raw) > max_bytes:
        raise InvalidImageError(
            f"Image is too large ({len(raw) / 1024 / 1024:.1f} MB); "
            f"limit is {max_bytes / 1024 / 1024:.0f} MB."
        )
    try:
        # verify() then re-open — verify() leaves the file object unusable for decode.
        Image.open(io.BytesIO(raw)).verify()
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is not a valid or is a corrupted image.") from exc
    return image.convert("RGB")


def resize_for_display(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Return the model-input-sized RGB image (for showing the 'preprocessed' view)."""
    return image.convert("RGB").resize(size, resample=Image.BILINEAR)


def _to_input_batch(resized: Image.Image) -> np.ndarray:
    """Turn an already-resized RGB image into a normalized (1, H, W, 3) float32 batch."""
    array = np.asarray(resized, dtype=np.float32) * RESCALE_FACTOR
    return np.expand_dims(array, axis=0)


def prepare_model_input(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Convert a PIL image into the normalized (1, H, W, 3) float32 batch tensor."""
    return _to_input_batch(resize_for_display(image, size))


def preprocess_image(image: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, np.ndarray]:
    """Full pipeline: returns (display_resized_image, model_input_batch)."""
    resized = resize_for_display(image, size)
    return resized, _to_input_batch(resized)
