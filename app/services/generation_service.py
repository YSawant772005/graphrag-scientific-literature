"""Application-level generation orchestration over the production AnswerGenerator.

The app never fabricates an answer. When the configured provider is unreachable or
returns an invalid structured response, the outcome carries a clear message and no
answer while retrieved evidence remains available separately.
"""

from __future__ import annotations

import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from app.services.retrieval_service import RetrievedChunk
from app.utils.config import safe_endpoint
from sci_graphrag.config import Settings
from sci_graphrag.generation import (
    AnswerGenerator,
    GeneratedAnswer,
    GenerationConfigurationError,
    GenerationError,
    GenerationResponseError,
)

ProviderProbe = Callable[[str, int, float], None]


@dataclass(frozen=True)
class ProviderStatus:
    """Result of a lightweight, non-generating provider reachability check."""

    available: bool
    provider: str
    model: str
    endpoint: str
    message: str


@dataclass(frozen=True)
class GenerationOutcome:
    """A generated answer or an explicit, non-fabricated failure state."""

    answer: GeneratedAnswer | None
    provider_available: bool
    message: str
    provider: str
    model: str
    attempted: bool = True

    @property
    def has_answer(self) -> bool:
        """Return whether a validated generated answer is present."""
        return self.answer is not None

    @property
    def sufficient_evidence(self) -> bool:
        """Return the model's evidence-sufficiency flag when an answer exists."""
        return bool(self.answer and self.answer.sufficient_evidence)


class GeneratorProtocol(Protocol):
    """The subset of the production AnswerGenerator used by the application."""

    def generate(
        self,
        question: str,
        evidence: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer: ...


def provider_endpoint(settings: Settings) -> str:
    """Return the configured provider endpoint for internal connection checks."""
    llm = settings.llm
    if llm.provider == "ollama":
        return llm.ollama_base_url
    if llm.provider == "openai":
        return llm.openai_base_url or "https://api.openai.com/v1"
    return llm.tgi_base_url


def provider_model(settings: Settings) -> str:
    """Return the configured model name for the active provider."""
    llm = settings.llm
    if llm.provider == "ollama":
        return llm.ollama_model
    if llm.provider == "openai":
        return llm.openai_model
    return llm.tgi_model


def _tcp_probe(host: str, port: int, timeout: float) -> None:
    with socket.create_connection((host, port), timeout=timeout):
        return None


def check_provider_availability(
    settings: Settings,
    *,
    timeout: float = 1.0,
    probe: ProviderProbe | None = None,
) -> ProviderStatus:
    """Check provider reachability without sending a generation request.

    For local HTTP providers this is a TCP reachability check, not a model check. A
    reachable endpoint can still reject a request if the model is not installed, so
    the UI reports reachability as a hint rather than a guarantee.
    """
    provider = settings.llm.provider
    model = provider_model(settings)
    endpoint = provider_endpoint(settings)
    display_endpoint = safe_endpoint(endpoint)

    if provider == "openai":
        if settings.llm.api_key is None:
            return ProviderStatus(
                available=False,
                provider=provider,
                model=model,
                endpoint=display_endpoint,
                message=("OpenAI generation requires OPENAI_API_KEY or GRAPHRAG_LLM__API_KEY."),
            )
        return ProviderStatus(
            available=True,
            provider=provider,
            model=model,
            endpoint=display_endpoint,
            message="OpenAI credentials are configured; the API is called only on generation.",
        )

    try:
        parsed = urlsplit(endpoint)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        host = None
        port = None
    if not host or parsed.scheme not in {"http", "https"}:
        return ProviderStatus(
            available=False,
            provider=provider,
            model=model,
            endpoint=display_endpoint,
            message="The configured provider endpoint is not a valid URL.",
        )
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    active_probe = probe or _tcp_probe
    try:
        active_probe(host, port, timeout)
    except OSError:
        return ProviderStatus(
            available=False,
            provider=provider,
            model=model,
            endpoint=display_endpoint,
            message=(
                f"{provider.title()} is not reachable at {display_endpoint}. Start the provider, "
                "or configure a different provider in .env."
            ),
        )
    return ProviderStatus(
        available=True,
        provider=provider,
        model=model,
        endpoint=display_endpoint,
        message=(
            f"{provider.title()} is reachable at {display_endpoint}. Model availability for "
            f"{model!r} is verified only when an answer is generated."
        ),
    )


class GenerationService:
    """Invoke the injected production answer generator and classify failures."""

    def __init__(
        self,
        settings: Settings,
        *,
        generator: GeneratorProtocol | None = None,
    ) -> None:
        self.settings = settings
        self.generator = generator or AnswerGenerator(settings)

    @property
    def provider(self) -> str:
        return self.settings.llm.provider

    @property
    def model(self) -> str:
        return provider_model(self.settings)

    def status(self, *, timeout: float = 1.0) -> ProviderStatus:
        """Return a non-generating provider reachability status."""
        return check_provider_availability(self.settings, timeout=timeout)

    def generate(
        self,
        question: str,
        evidence: Sequence[RetrievedChunk],
    ) -> GenerationOutcome:
        """Generate a grounded answer, or return an explicit failure state."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        if not evidence:
            return GenerationOutcome(
                answer=None,
                provider_available=True,
                message=(
                    "No retrieved evidence is available, so no answer was generated. "
                    "Run a search that returns evidence first."
                ),
                provider=self.provider,
                model=self.model,
                attempted=False,
            )
        if any(not chunk.text.strip() for chunk in evidence):
            return GenerationOutcome(
                answer=None,
                provider_available=True,
                message=(
                    "At least one retrieved passage is empty, so no answer was generated. "
                    "Retrieved evidence remains available below."
                ),
                provider=self.provider,
                model=self.model,
                attempted=False,
            )

        try:
            answer = self.generator.generate(question.strip(), evidence)
        except GenerationConfigurationError as exc:
            return GenerationOutcome(
                answer=None,
                provider_available=False,
                message=f"Generation is not configured correctly: {exc}",
                provider=self.provider,
                model=self.model,
            )
        except GenerationResponseError as exc:
            return GenerationOutcome(
                answer=None,
                provider_available=True,
                message=(
                    "The generation provider responded, but the structured answer failed "
                    f"validation: {exc}"
                ),
                provider=self.provider,
                model=self.model,
            )
        except GenerationError as exc:
            return GenerationOutcome(
                answer=None,
                provider_available=False,
                message=(
                    f"Generation provider {self.provider!r} is unavailable or failed: {exc} "
                    "Retrieved evidence remains available below."
                ),
                provider=self.provider,
                model=self.model,
            )

        return GenerationOutcome(
            answer=answer,
            provider_available=True,
            message="",
            provider=answer.provider,
            model=answer.model,
        )


__all__ = [
    "GenerationOutcome",
    "GenerationService",
    "GeneratorProtocol",
    "ProviderProbe",
    "ProviderStatus",
    "check_provider_availability",
    "provider_endpoint",
    "provider_model",
]
