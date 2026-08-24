"""File / upload helper utilities."""

from app.core.config import get_settings
from app.core.exceptions import InvalidImageError


def check_mime_type(content_type: str | None) -> None:
    """Reject uploads whose declared MIME type isn't an allowed image type."""
    settings = get_settings()
    if content_type is None or content_type.lower() not in settings.allowed_mime_list:
        raise InvalidImageError(
            f"Unsupported content type '{content_type}'. "
            f"Allowed: {', '.join(settings.allowed_mime_list)}."
        )
