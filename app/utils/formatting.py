"""Display-safe formatting, grouping, and citation verification helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.services.graph_service import GraphSubgraph
from sci_graphrag.generation import AnswerCitation, GeneratedAnswer
from sci_graphrag.retrieval import RetrievedChunk


def safe_text(value: object, *, limit: int | None = None) -> str:
    """Return collapsed plain text, optionally truncated with an ellipsis."""
    if value is None:
        return ""
    text = " ".join(str(value).split())
    if limit is not None and len(text) > limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    return text


def format_pmid(article_id: str) -> str:
    """Format an Article identifier cleanly as ``PMID <id>`` without doubling prefixes."""
    cleaned = article_id.strip()
    if cleaned.casefold().startswith("pmid:"):
        cleaned = cleaned[5:].strip()
    return f"PMID {cleaned}"


def format_score(value: float | None, *, digits: int = 4) -> str:
    """Format a numeric score without pretending missing values are zero."""
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def deduplicate_display_chunks(
    chunks: Sequence[RetrievedChunk],
) -> tuple[tuple[RetrievedChunk, ...], int]:
    """Keep the first occurrence of each Chunk ID for display."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    removed = 0
    for chunk in chunks:
        if chunk.chunk_id in seen:
            removed += 1
            continue
        seen.add(chunk.chunk_id)
        unique.append(chunk)
    return tuple(unique), removed


def chunk_lookup(chunks: Sequence[RetrievedChunk]) -> dict[str, RetrievedChunk]:
    """Map Chunk IDs to the first displayed occurrence."""
    lookup: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        lookup.setdefault(chunk.chunk_id, chunk)
    return lookup


def group_chunks_by_article(
    chunks: Sequence[RetrievedChunk],
) -> dict[str, tuple[RetrievedChunk, ...]]:
    """Group ranked chunks by Article ID while preserving retrieval order."""
    grouped: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.article_id, []).append(chunk)
    return {article_id: tuple(items) for article_id, items in grouped.items()}


def article_titles_from_subgraph(subgraph: GraphSubgraph | None) -> dict[str, str]:
    """Return only persisted Article titles from the supplied query-scoped subgraph."""
    if subgraph is None:
        return {}
    titles: dict[str, str] = {}
    for node in subgraph.nodes:
        if node.kind != "article" or not node.node_id.startswith("article:"):
            continue
        article_id = node.node_id.removeprefix("article:")
        title = node.article_title or node.label
        if title != f"PMID {article_id}":
            titles[article_id] = title
    return titles


@dataclass(frozen=True)
class CitationView:
    """A citation paired with the retrieved Chunk it must refer to."""

    citation: AnswerCitation
    chunk: RetrievedChunk | None
    verified: bool


@dataclass(frozen=True)
class CitationSummary:
    """Verified citation links plus a count of citations that failed validation."""

    views: tuple[CitationView, ...]
    unverified_count: int

    @property
    def verified(self) -> tuple[CitationView, ...]:
        return tuple(view for view in self.views if view.verified)

    @property
    def has_citations(self) -> bool:
        return bool(self.views)


def build_citation_summary(
    answer: GeneratedAnswer,
    chunks: Sequence[RetrievedChunk],
) -> CitationSummary:
    """Resolve every citation to an actually retrieved Chunk.

    A citation is verified only when its Chunk ID exists in the displayed evidence and
    its Article ID matches that Chunk. Unverified citations are surfaced as warnings,
    never rendered as if they were valid sources.
    """
    lookup = chunk_lookup(chunks)
    views: list[CitationView] = []
    unverified = 0
    for citation in answer.citations:
        chunk = lookup.get(citation.chunk_id)
        verified = (
            chunk is not None
            and chunk.article_id == citation.article_id
            and (citation.source_text is None or citation.source_text == chunk.text)
        )
        if not verified:
            unverified += 1
        views.append(CitationView(citation=citation, chunk=chunk, verified=verified))
    return CitationSummary(views=tuple(views), unverified_count=unverified)


__all__ = [
    "CitationSummary",
    "CitationView",
    "article_titles_from_subgraph",
    "build_citation_summary",
    "chunk_lookup",
    "deduplicate_display_chunks",
    "format_pmid",
    "format_score",
    "group_chunks_by_article",
    "safe_text",
]
