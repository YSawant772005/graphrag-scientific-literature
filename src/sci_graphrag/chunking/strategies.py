"""Fixed-size, sentence-based, and semantic chunking strategies."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from sci_graphrag.chunking.models import Chunk
from sci_graphrag.chunking.tokenization import (
    count_tokens_in_span,
    sentence_spans,
    slice_span,
    token_spans,
)

StrategyName = Literal["fixed", "sentence", "semantic"]
EmbeddingFunction = Callable[[Sequence[str]], Any]


class ArticleLike(Protocol):
    pmid: int
    abstract: str


def _token_bounds(
    tokens: Sequence[tuple[int, int]], start: int, end: int
) -> tuple[int, int]:
    starts = [token_start for token_start, _ in tokens]
    ends = [token_end for _, token_end in tokens]
    return bisect_left(starts, start), bisect_right(ends, end)


def _span_windows(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
) -> list[tuple[int, int]]:
    local_tokens = token_spans(text[start:end])
    if not local_tokens:
        return []
    windows: list[tuple[int, int]] = []
    token_offset = 0
    while token_offset < len(local_tokens):
        window = local_tokens[token_offset : token_offset + max_tokens]
        if not window:
            break
        windows.append((start + window[0][0], start + window[-1][1]))
        token_offset += max_tokens
    return windows


def chunk_fixed(
    article_id: str,
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[Chunk]:
    """Create overlapping token windows while preserving source spans."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be in [0, max_tokens)")
    tokens = token_spans(text)
    if not tokens:
        return []
    step = max_tokens - overlap_tokens
    chunks: list[Chunk] = []
    start_token = 0
    while start_token < len(tokens):
        end_token = min(start_token + max_tokens, len(tokens))
        start_char = tokens[start_token][0]
        end_char = tokens[end_token - 1][1]
        chunks.append(
            Chunk(
                chunk_id=f"{article_id}:fixed:{len(chunks):04d}",
                article_id=article_id,
                strategy="fixed",
                text=slice_span(text, start_char, end_char),
                token_count=end_token - start_token,
                chunk_index=len(chunks),
                start_token=start_token,
                end_token=end_token,
            )
        )
        if end_token >= len(tokens):
            break
        start_token += step
    return chunks


def chunk_sentences(
    article_id: str,
    text: str,
    *,
    max_tokens: int,
) -> list[Chunk]:
    """Group complete sentences into chunks bounded by a token cap."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    sentences = sentence_spans(text)
    tokens = token_spans(text)
    chunks: list[Chunk] = []
    current_start: int | None = None
    current_end: int | None = None
    current_tokens = 0

    def flush() -> None:
        nonlocal current_start, current_end, current_tokens
        if current_start is None or current_end is None:
            return
        start_token, end_token = _token_bounds(tokens, current_start, current_end)
        chunks.append(
            Chunk(
                chunk_id=f"{article_id}:sentence:{len(chunks):04d}",
                article_id=article_id,
                strategy="sentence",
                text=slice_span(text, current_start, current_end),
                token_count=end_token - start_token,
                chunk_index=len(chunks),
                start_token=start_token,
                end_token=end_token,
            )
        )
        current_start = None
        current_end = None
        current_tokens = 0

    for sentence_start, sentence_end in sentences:
        sentence_tokens = count_tokens_in_span(text, sentence_start, sentence_end)
        if sentence_tokens > max_tokens:
            flush()
            for window_start, window_end in _span_windows(
                text, sentence_start, sentence_end, max_tokens
            ):
                start_token, end_token = _token_bounds(tokens, window_start, window_end)
                chunks.append(
                    Chunk(
                        chunk_id=f"{article_id}:sentence:{len(chunks):04d}",
                        article_id=article_id,
                        strategy="sentence",
                        text=slice_span(text, window_start, window_end),
                        token_count=end_token - start_token,
                        chunk_index=len(chunks),
                        start_token=start_token,
                        end_token=end_token,
                    )
                )
            continue
        if current_start is None:
            current_start = sentence_start
            current_end = sentence_end
            current_tokens = sentence_tokens
        elif current_tokens + sentence_tokens <= max_tokens:
            current_end = sentence_end
            current_tokens += sentence_tokens
        else:
            flush()
            current_start = sentence_start
            current_end = sentence_end
            current_tokens = sentence_tokens
    flush()
    return chunks


def _cluster_labels(
    embeddings: np.ndarray,
    *,
    target_clusters: int,
    clustering: Literal["agglomerative", "hdbscan"],
) -> np.ndarray:
    if embeddings.shape[0] == 1:
        return np.zeros(1, dtype=int)
    if clustering == "hdbscan":
        try:
            import hdbscan
        except ImportError as exc:
            raise RuntimeError(
                "HDBSCAN chunking was requested but the optional 'hdbscan' package "
                "is not installed."
            ) from exc
        clusterer = hdbscan.HDBSCAN(min_cluster_size=2, metric="euclidean")
        return clusterer.fit_predict(embeddings)
    model = AgglomerativeClustering(
        n_clusters=target_clusters,
        metric="cosine",
        linkage="average",
    )
    return model.fit_predict(embeddings)


def chunk_semantic(
    article_id: str,
    text: str,
    *,
    max_tokens: int,
    embed_fn: EmbeddingFunction,
    clustering: Literal["agglomerative", "hdbscan"] = "agglomerative",
    diagnostics: list[dict[str, Any]] | None = None,
) -> list[Chunk]:
    """Cluster sentence embeddings and keep source-order contiguous segments.

    HDBSCAN noise/unassigned sentences (label -1) are preserved as their own
    singleton segments rather than being dropped.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    sentences = sentence_spans(text)
    if not sentences:
        return []
    sentence_texts = [slice_span(text, start, end) for start, end in sentences]
    tokens = token_spans(text)
    total_tokens = max(1, sum(count_tokens_in_span(text, start, end) for start, end in sentences))
    target_clusters = max(1, min(len(sentences), math.ceil(total_tokens / max_tokens)))
    embeddings = np.asarray(embed_fn(sentence_texts), dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(sentences):
        raise ValueError("embed_fn must return one embedding row per sentence")
    labels = _cluster_labels(
        embeddings,
        target_clusters=target_clusters,
        clustering=clustering,
    )

    if diagnostics is not None:
        for index, (sentence, embedding, label) in enumerate(
            zip(sentence_texts, embeddings, labels, strict=True)
        ):
            diagnostics.append(
                {
                    "article_id": article_id,
                    "sentence_index": index,
                    "sentence": sentence,
                    "cluster_label": int(label),
                    "embedding": [float(value) for value in embedding],
                }
            )

    groups: list[tuple[int, list[int]]] = []
    for index, label in enumerate(int(value) for value in labels):
        if label == -1:
            groups.append((-1, [index]))
        elif groups and groups[-1][0] == label and groups[-1][1][-1] == index - 1:
            groups[-1][1].append(index)
        else:
            groups.append((label, [index]))

    chunks: list[Chunk] = []
    for cluster_label, indices in groups:
        group_start = sentences[indices[0]][0]
        group_end = sentences[indices[-1]][1]
        group_tokens = count_tokens_in_span(text, group_start, group_end)
        spans = (
            [(group_start, group_end)]
            if group_tokens <= max_tokens
            else _span_windows(text, group_start, group_end, max_tokens)
        )
        for span_start, span_end in spans:
            start_token, end_token = _token_bounds(tokens, span_start, span_end)
            chunks.append(
                Chunk(
                    chunk_id=f"{article_id}:semantic:{len(chunks):04d}",
                    article_id=article_id,
                    strategy="semantic",
                    text=slice_span(text, span_start, span_end),
                    token_count=end_token - start_token,
                    chunk_index=len(chunks),
                    start_token=start_token,
                    end_token=end_token,
                    sentence_start=indices[0],
                    sentence_end=indices[-1] + 1,
                    cluster_label=cluster_label,
                )
            )
    return chunks


def chunk_article(
    article_id: str,
    text: str,
    *,
    strategy: StrategyName,
    max_tokens: int,
    overlap_tokens: int = 0,
    embed_fn: EmbeddingFunction | None = None,
    clustering: Literal["agglomerative", "hdbscan"] = "agglomerative",
    diagnostics: list[dict[str, Any]] | None = None,
) -> list[Chunk]:
    """Dispatch one article to the requested chunking strategy."""
    if strategy == "fixed":
        return chunk_fixed(
            article_id,
            text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
    if strategy == "sentence":
        return chunk_sentences(article_id, text, max_tokens=max_tokens)
    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError("Semantic chunking requires an embed_fn")
        return chunk_semantic(
            article_id,
            text,
            max_tokens=max_tokens,
            embed_fn=embed_fn,
            clustering=clustering,
            diagnostics=diagnostics,
        )
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def chunk_corpus(
    articles: Sequence[ArticleLike],
    *,
    fixed_max_tokens: int,
    fixed_overlap_tokens: int,
    sentence_max_tokens: int,
    semantic_max_tokens: int,
    embed_fn: EmbeddingFunction,
    clustering: Literal["agglomerative", "hdbscan"] = "agglomerative",
    diagnostics: list[dict[str, Any]] | None = None,
    diagnostics_max_articles: int | None = None,
) -> dict[str, list[Chunk]]:
    """Chunk every article with all three strategies."""
    all_chunks: dict[str, list[Chunk]] = {
        "fixed": [],
        "sentence": [],
        "semantic": [],
    }
    for article_index, article in enumerate(articles):
        article_id = str(article.pmid)
        all_chunks["fixed"].extend(
            chunk_fixed(
                article_id,
                article.abstract,
                max_tokens=fixed_max_tokens,
                overlap_tokens=fixed_overlap_tokens,
            )
        )
        all_chunks["sentence"].extend(
            chunk_sentences(article_id, article.abstract, max_tokens=sentence_max_tokens)
        )
        article_diagnostics = (
            diagnostics
            if diagnostics is not None
            and (
                diagnostics_max_articles is None
                or article_index < diagnostics_max_articles
            )
            else None
        )
        all_chunks["semantic"].extend(
            chunk_semantic(
                article_id,
                article.abstract,
                max_tokens=semantic_max_tokens,
                embed_fn=embed_fn,
                clustering=clustering,
                diagnostics=article_diagnostics,
            )
        )
    return all_chunks
