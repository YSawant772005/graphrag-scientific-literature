"""Provider-backed decomposition for complex scientific questions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from app.services.generation_service import check_provider_availability
from sci_graphrag.config import Settings
from sci_graphrag.generation import AnswerGenerator

_WORD = re.compile(r"[a-z0-9][a-z0-9-]{2,}", re.IGNORECASE)
_STOPWORDS = {
    "about",
    "after",
    "among",
    "and",
    "are",
    "does",
    "from",
    "have",
    "into",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "those",
    "through",
    "what",
    "when",
    "where",
    "why",
    "which",
    "with",
}


class QueryDecompositionUnavailable(RuntimeError):
    """Raised when no configured provider/model can perform decomposition."""


class QueryDecompositionError(RuntimeError):
    """Raised when a provider returns invalid or irrelevant subquestions."""


@dataclass(frozen=True)
class DecompositionStatus:
    available: bool
    message: str


@dataclass(frozen=True)
class QueryDecompositionResult:
    original_question: str
    used: bool
    subquestions: tuple[str, ...]
    message: str


class DecompositionGenerator(Protocol):
    def generate_json(self, messages: list[dict[str, str]]) -> Mapping[str, Any]: ...


def _terms(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text) if word.casefold() not in _STOPWORDS}


def _normalized_question(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def validate_decomposition(
    payload: Mapping[str, Any],
    original_question: str,
    *,
    max_subquestions: int,
) -> tuple[str, ...]:
    """Validate a provider response's shape, bounds, uniqueness, and lexical relevance."""
    if set(payload) != {"use_decomposition", "subquestions"}:
        raise QueryDecompositionError(
            "Decomposition response must contain exactly the required fields."
        )
    use_decomposition = payload["use_decomposition"]
    subquestions = payload["subquestions"]
    if not isinstance(use_decomposition, bool) or not isinstance(subquestions, list):
        raise QueryDecompositionError("Decomposition response has invalid field types.")
    if not use_decomposition:
        if subquestions:
            raise QueryDecompositionError(
                "A response that declines decomposition must not include subquestions."
            )
        return ()
    original_terms = _terms(original_question)
    if not original_terms:
        raise QueryDecompositionError(
            "The original question has no meaningful terms to validate against."
        )
    if not 2 <= len(subquestions) <= max_subquestions:
        raise QueryDecompositionError(
            f"Decomposition must provide between 2 and {max_subquestions} subquestions."
        )

    seen: set[str] = set()
    validated: list[str] = []
    for subquestion in subquestions:
        if not isinstance(subquestion, str):
            raise QueryDecompositionError("Every subquestion must be a string.")
        normalized = " ".join(subquestion.split())
        key = normalized.casefold()
        if not 8 <= len(normalized) <= 500:
            raise QueryDecompositionError(
                "Each subquestion must contain between 8 and 500 characters."
            )
        key = _normalized_question(normalized)
        if key == _normalized_question(original_question) or key in seen:
            raise QueryDecompositionError(
                "Subquestions must be distinct from each other and the original."
            )
        if len(_terms(normalized) & original_terms) < min(2, len(original_terms)):
            raise QueryDecompositionError(
                "A subquestion does not share a meaningful term with the original question."
            )
        seen.add(key)
        validated.append(normalized)
    return tuple(validated)


class ProviderBackedQueryDecomposer:
    """Ask the selected configured provider whether a complex question needs decomposition."""

    def __init__(
        self,
        settings: Settings,
        *,
        generator: DecompositionGenerator | None = None,
    ) -> None:
        self.settings = settings
        self.generator = generator or AnswerGenerator(settings)

    def status(self) -> DecompositionStatus:
        status = check_provider_availability(self.settings)
        return DecompositionStatus(
            available=status.available,
            message=(
                f"Query decomposition is ready with {status.provider} / {status.model}."
                if status.available
                else f"Query decomposition is unavailable: {status.message}"
            ),
        )

    def decompose(self, question: str) -> QueryDecompositionResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        original_question = question.strip()
        status = self.status()
        if not status.available:
            raise QueryDecompositionUnavailable(status.message)

        maximum = self.settings.llm.max_subquestions
        messages = [
            {
                "role": "system",
                "content": (
                    "Decide whether the original scientific question genuinely needs "
                    "multiple focused searches. Keep simple, single-aspect questions intact. "
                    "If decomposition is useful, create only the smallest set of distinct "
                    "subquestions needed to cover the original question. Preserve its "
                    "population, intervention or exposure, comparator, outcomes, and time "
                    "frame when present. Do not introduce new topics or assumptions. "
                    f"Return exactly one JSON object with fields use_decomposition (boolean) "
                    f"and subquestions (array of strings), with at most {maximum} subquestions. "
                    "When no decomposition is needed, return false and an empty array."
                ),
            },
            {
                "role": "user",
                "content": f"Original question:\n{original_question}",
            },
        ]
        payload = self.generator.generate_json(messages)

        subquestions = validate_decomposition(
            payload,
            original_question,
            max_subquestions=maximum,
        )
        if not subquestions:
            return QueryDecompositionResult(
                original_question=original_question,
                used=False,
                subquestions=(),
                message="The provider judged that this question does not need decomposition.",
            )
        return QueryDecompositionResult(
            original_question=original_question,
            used=True,
            subquestions=subquestions,
            message=f"Decomposition is using {len(subquestions)} validated subquestions.",
        )


__all__ = [
    "DecompositionStatus",
    "ProviderBackedQueryDecomposer",
    "QueryDecompositionError",
    "QueryDecompositionResult",
    "QueryDecompositionUnavailable",
    "validate_decomposition",
]
