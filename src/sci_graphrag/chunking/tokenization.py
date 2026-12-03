"""Lightweight word-token and sentence span helpers for chunking."""

from __future__ import annotations

import re

TOKEN_PATTERN = re.compile(r"\S+")
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def token_spans(text: str) -> list[tuple[int, int]]:
    """Return whitespace-delimited token spans without losing source offsets."""
    return [(match.start(), match.end()) for match in TOKEN_PATTERN.finditer(text)]


def token_count(text: str) -> int:
    """Count whitespace-delimited tokens."""
    return sum(1 for _ in TOKEN_PATTERN.finditer(text))


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentence spans using deterministic punctuation boundaries."""
    if not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for match in SENTENCE_BOUNDARY_PATTERN.finditer(text):
        trimmed = _trim_span(text, start, match.start())
        if trimmed is not None:
            spans.append(trimmed)
        start = match.end()
    trimmed = _trim_span(text, start, len(text))
    if trimmed is not None:
        spans.append(trimmed)
    return spans or [(0, len(text))]


def count_tokens_in_span(text: str, start: int, end: int) -> int:
    """Count whitespace tokens inside a source span."""
    return token_count(text[start:end])


def slice_span(text: str, start: int, end: int) -> str:
    """Return the exact source text for a span."""
    return text[start:end]
