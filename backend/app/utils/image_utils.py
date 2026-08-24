"""Image helper utilities (encoding for API responses)."""

import base64
import io

from PIL import Image


def pil_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image as a base64 data URI (PNG)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
