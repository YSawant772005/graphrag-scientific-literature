"""Application configuration loading and shared validation constants."""

from __future__ import annotations

from urllib.parse import urlsplit

from sci_graphrag.config import Settings, get_settings

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20


class AppConfigurationError(RuntimeError):
    """Raised when the application cannot load a valid project configuration."""


def load_settings() -> Settings:
    """Load the typed project settings, translating failures into a UI-safe error."""
    try:
        return get_settings()
    except Exception as exc:  # pragma: no cover - depends on local environment files
        raise AppConfigurationError(
            "Could not load the project configuration. Check .env, environment variables, "
            "and the project root."
        ) from exc


def validate_top_k(value: object) -> int:
    """Validate the requested result count against the application bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("The number of retrieved results must be an integer.")
    if not MIN_TOP_K <= value <= MAX_TOP_K:
        raise ValueError(
            f"The number of retrieved results must be between {MIN_TOP_K} and {MAX_TOP_K}."
        )
    return value


def safe_endpoint(value: str) -> str:
    """Return only an endpoint origin, excluding credentials, paths, and query values."""
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return "Invalid endpoint"
    if not parsed.scheme or not hostname:
        return "Invalid endpoint"

    host = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host}:{port}" if port is not None else host
    return f"{parsed.scheme.lower()}://{netloc}"
