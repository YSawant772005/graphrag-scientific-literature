"""Application configuration loading and shared validation constants."""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urlsplit

from sci_graphrag.config import Settings, get_settings, reload_settings

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20

_STANDARD_SECRET_KEYS = {
    "HF_TOKEN",
    "NCBI_API_KEY",
    "NCBI_EMAIL",
    "NEO4J_PASSWORD",
    "OLLAMA_API_KEY",
    "OPENAI_API_KEY",
    "TGI_API_KEY",
}


class AppConfigurationError(RuntimeError):
    """Raised when the application cannot load a valid project configuration."""


def _flatten_secrets(
    secrets: Mapping[str, object],
    *,
    prefix: str = "",
) -> dict[str, str]:
    """Flatten Streamlit secrets into GRAPHRAG_* or standard top-level env vars."""
    flattened: dict[str, str] = {}
    for raw_key, value in secrets.items():
        key = str(raw_key).strip()
        if not key:
            continue
        if isinstance(value, Mapping):
            upper = key.upper()
            nested_prefix = (
                f"{prefix}__{upper}"
                if prefix
                else (upper if upper.startswith("GRAPHRAG_") else f"GRAPHRAG_{upper}")
            )
            flattened.update(_flatten_secrets(value, prefix=nested_prefix))
            continue
        if value is None:
            continue
        text = str(value)
        if not prefix:
            upper = key.upper()
            is_standard = upper in _STANDARD_SECRET_KEYS or upper.startswith("GRAPHRAG_")
            env_key = upper if is_standard else key
        else:
            env_key = f"{prefix}__{key.upper()}"
        flattened[env_key] = text
    return flattened


def _sync_streamlit_secrets() -> bool:
    """Populate missing environment variables from Streamlit Cloud secrets."""
    try:
        import streamlit as st

        raw_secrets = dict(st.secrets)
    except Exception:
        return False

    updated = False
    for key, value in _flatten_secrets(raw_secrets).items():
        if key not in os.environ and value:
            os.environ[key] = value
            updated = True
    return updated


def load_settings() -> Settings:
    """Load the typed project settings, translating failures into a UI-safe error."""
    try:
        if _sync_streamlit_secrets():
            return reload_settings()
        return get_settings()
    except Exception as exc:  # pragma: no cover - depends on local environment files
        raise AppConfigurationError(
            "Could not load the project configuration. Check Streamlit secrets, .env, "
            "and environment variables."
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
