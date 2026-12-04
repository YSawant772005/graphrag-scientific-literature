"""Optional query-decomposition interface reserved for Phase 5.

Phase 5.1 deliberately does not invent a decomposition algorithm. Decomposition would
require a working LLM provider and a reviewed prompt contract, so this module exposes
the integration point and an explicit unavailable status rather than a stub that
pretends to decompose questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from sci_graphrag.config import Settings


class QueryDecompositionUnavailable(RuntimeError):
    """Raised when decomposition is requested before an implementation exists."""


@dataclass(frozen=True)
class DecompositionStatus:
    """Whether the optional decomposition feature can be used."""

    available: bool
    message: str


class QueryDecomposer(Protocol):
    """Integration point for a future provider-backed decomposition implementation."""

    def status(self) -> DecompositionStatus: ...

    def decompose(self, question: str) -> tuple[str, ...]: ...


class ProviderBackedQueryDecomposer:
    """Placeholder interface; no algorithm is implemented in Phase 5.1."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def status(self) -> DecompositionStatus:
        provider = self.settings.llm.provider
        return DecompositionStatus(
            available=False,
            message=(
                "Query decomposition is an interface placeholder in Phase 5.1. It requires "
                f"a reviewed LLM prompt and a working {provider!r} provider; no decomposition "
                "algorithm has been implemented or validated yet."
            ),
        )

    def decompose(self, question: str) -> tuple[str, ...]:
        raise QueryDecompositionUnavailable(self.status().message)


__all__ = [
    "DecompositionStatus",
    "ProviderBackedQueryDecomposer",
    "QueryDecomposer",
    "QueryDecompositionUnavailable",
]
