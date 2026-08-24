"""Grad-CAM explainability for the grain-classifier models.

Adapted (not copied) from the standard Keras Grad-CAM recipe. Key adaptations for
these models:

- Robust last-conv discovery that skips the 1-channel spatial-attention convs the
  CBAM/MSCA blocks append after the backbone (those make useless heatmaps); it
  prefers a multi-channel conv feature map, and the registry pins the backbone's
  final conv per model as the authoritative target.
- Never raises into the request path: any failure returns
  {"available": False, "reason": ...} so prediction still succeeds.
- Returns frontend-friendly base64 PNGs (heatmap + overlay), never raw arrays or
  filesystem paths.
"""

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

matplotlib.use("Agg")  # headless backend
from matplotlib import colormaps  # noqa: E402  (mpl >= 3.6; cm.get_cmap removed in 3.9)

from app.core.logging import get_logger
from app.utils.image_utils import pil_to_base64_png

logger = get_logger(__name__)

_CONV_TYPES = (
    tf.keras.layers.Conv2D,
    tf.keras.layers.DepthwiseConv2D,
    tf.keras.layers.SeparableConv2D,
)


def find_last_conv_layer(model: tf.keras.Model) -> str | None:
    """Return the name of the last multi-channel spatial conv layer, or None.

    Walks layers in reverse and returns the first Conv2D/DepthwiseConv2D/
    SeparableConv2D whose output is a 4D tensor with more than one channel
    (skipping the 1-channel spatial-attention convs).
    """
    for layer in reversed(model.layers):
        if not isinstance(layer, _CONV_TYPES):
            continue
        shape = getattr(layer, "output_shape", None)
        if shape is None:
            try:
                shape = layer.output.shape
            except Exception:  # noqa: BLE001
                continue
        if len(shape) == 4 and shape[-1] and shape[-1] > 1:
            return layer.name
    return None


def _resolve_layer(model: tf.keras.Model, preferred: str | None) -> str | None:
    """Use the preferred (registry) layer if present and 4D; else auto-discover."""
    if preferred:
        try:
            layer = model.get_layer(preferred)
            shape = getattr(layer, "output_shape", None) or layer.output.shape
            if len(shape) == 4:
                return preferred
        except Exception:  # noqa: BLE001
            logger.warning("Preferred Grad-CAM layer '%s' unavailable; auto-discovering.", preferred)
    return find_last_conv_layer(model)


def make_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    last_conv_layer_name: str,
    pred_index: int | None = None,
) -> np.ndarray | None:
    """Compute a normalized [0,1] Grad-CAM heatmap, or None if it cannot be produced."""
    try:
        conv_output = model.get_layer(last_conv_layer_name).output
    except Exception as exc:  # noqa: BLE001
        logger.warning("Grad-CAM: layer '%s' not found: %s", last_conv_layer_name, exc)
        return None

    grad_model = tf.keras.models.Model(model.inputs, [conv_output, model.output])

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array, training=False)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_out)
    if grads is None:
        logger.warning("Grad-CAM: gradients are None (non-differentiable path).")
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if float(max_val) <= 1e-10:
        logger.warning("Grad-CAM: heatmap is all-zero after ReLU.")
        return None
    heatmap = heatmap / max_val
    return heatmap.numpy()


def _colorize_heatmap(heatmap: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Map a [0,1] heatmap through the 'jet' colormap and resize to (w, h)=size."""
    jet = colormaps["jet"]
    colored = jet(np.uint8(255 * heatmap))[:, :, :3]  # drop alpha
    heat_img = Image.fromarray(np.uint8(colored * 255)).resize(size, resample=Image.BILINEAR)
    return heat_img


def render_gradcam(
    display_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> tuple[str, str]:
    """Return (heatmap_png_b64, overlay_png_b64) sized to the display image."""
    base = display_image.convert("RGB")
    size = base.size  # (w, h)
    heat_img = _colorize_heatmap(heatmap, size)

    base_arr = np.asarray(base, dtype=np.float32)
    heat_arr = np.asarray(heat_img, dtype=np.float32)
    overlay = np.uint8(np.clip(heat_arr * alpha + base_arr, 0, 255))
    overlay_img = Image.fromarray(overlay)

    return pil_to_base64_png(heat_img), pil_to_base64_png(overlay_img)


def generate_gradcam(
    model: tf.keras.Model,
    img_array: np.ndarray,
    display_image: Image.Image,
    preferred_layer: str | None,
    pred_index: int,
) -> dict:
    """Full Grad-CAM for one prediction. Always returns a dict; never raises.

    Returns:
        {"available": True, "layer": str, "heatmap": <b64>, "overlay": <b64>}
        or {"available": False, "reason": str}
    """
    try:
        layer_name = _resolve_layer(model, preferred_layer)
        if layer_name is None:
            return {"available": False, "reason": "No compatible convolutional layer found."}

        heatmap = make_gradcam_heatmap(model, img_array, layer_name, pred_index)
        if heatmap is None:
            return {"available": False, "reason": f"Could not compute a heatmap from layer '{layer_name}'."}

        heatmap_b64, overlay_b64 = render_gradcam(display_image, heatmap)
        return {
            "available": True,
            "layer": layer_name,
            "heatmap": heatmap_b64,
            "overlay": overlay_b64,
        }
    except Exception as exc:  # noqa: BLE001 — Grad-CAM must never break prediction
        logger.exception("Grad-CAM failed: %s", exc)
        return {"available": False, "reason": f"Grad-CAM error: {exc}"}
