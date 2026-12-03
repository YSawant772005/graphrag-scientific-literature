"""End-to-end Phase 1 pipeline: ingest, chunk, embed, and visualize."""

from __future__ import annotations

import logging
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sci_graphrag.chunking import Chunk, chunk_corpus
from sci_graphrag.config import Settings
from sci_graphrag.embeddings import SentenceTransformerEncoder
from sci_graphrag.ingestion import IngestionResult, run_ingestion
from sci_graphrag.io import ensure_dir, sha256_file, write_json, write_jsonl
from sci_graphrag.visualization import (
    plot_chunk_length_distributions,
    plot_semantic_clusters,
)

LOGGER = logging.getLogger(__name__)


def _strategy_summary(chunks: list[Chunk]) -> dict[str, Any]:
    token_counts = [chunk.token_count for chunk in chunks]
    return {
        "chunk_count": len(chunks),
        "article_count": len({chunk.article_id for chunk in chunks}),
        "token_count_total": sum(token_counts),
        "token_count_mean": round(statistics.mean(token_counts), 3) if token_counts else 0.0,
        "token_count_min": min(token_counts) if token_counts else 0,
        "token_count_max": max(token_counts) if token_counts else 0,
    }


def run_phase1(
    settings: Settings,
    *,
    ingestion: IngestionResult | None = None,
    skip_embeddings: bool = False,
    semantic_diagnostic_articles: int = 5,
) -> dict[str, Any]:
    """Run Phase 1 and return an auditable summary."""
    result = ingestion or run_ingestion(settings)
    chunkable = [
        article
        for article in result.articles
        if article.has_abstract and not article.retraction_flag
    ]
    if not chunkable:
        raise RuntimeError("No chunkable articles were produced by ingestion")

    chunks_dir = ensure_dir(Path(settings.paths.chunks_dir))
    embeddings_dir = ensure_dir(Path(settings.paths.embeddings_dir))
    manifests_dir = ensure_dir(Path(settings.paths.manifests_dir))
    reports_dir = ensure_dir(Path(settings.paths.reports_dir))
    figures_dir = ensure_dir(reports_dir / "figures")
    tables_dir = ensure_dir(reports_dir / "tables")

    encoder = SentenceTransformerEncoder(settings)
    LOGGER.info("Encoding sentences for semantic chunking of %d articles", len(chunkable))
    diagnostics: list[dict[str, Any]] = []
    chunks_by_strategy = chunk_corpus(
        chunkable,
        fixed_max_tokens=settings.chunking.fixed_max_tokens,
        fixed_overlap_tokens=settings.chunking.fixed_overlap_tokens,
        sentence_max_tokens=settings.chunking.sentence_max_tokens,
        semantic_max_tokens=settings.chunking.semantic_max_tokens,
        embed_fn=encoder.encode,
        clustering=settings.chunking.clustering_algorithm,
        diagnostics=diagnostics,
        diagnostics_max_articles=semantic_diagnostic_articles,
    )

    chunk_paths: dict[str, Path] = {}
    for strategy, chunks in chunks_by_strategy.items():
        path = chunks_dir / f"chunks_{strategy}.jsonl"
        write_jsonl(path, (chunk.to_dict() for chunk in chunks))
        chunk_paths[strategy] = path
        LOGGER.info("Wrote %d %s chunks to %s", len(chunks), strategy, path)

    embedding_paths: dict[str, Path] = {}
    embedding_summary: dict[str, Any] = {
        "model_name": settings.embedding.model_name,
        "expected_dimension": settings.embedding.dimension,
        "actual_dimension": encoder.dimension,
        "files": {},
    }
    if not skip_embeddings:
        for strategy, chunks in chunks_by_strategy.items():
            LOGGER.info("Encoding %d %s chunks", len(chunks), strategy)
            rows = encoder.encode_chunks(chunks)
            if any(len(row["embedding"]) != settings.embedding.dimension for row in rows):
                raise RuntimeError(f"{strategy} embeddings do not match the 384-dim contract")
            path = embeddings_dir / f"embeddings_{strategy}.jsonl"
            write_jsonl(path, rows)
            embedding_paths[strategy] = path
            embedding_summary["files"][strategy] = {
                "path": str(path),
                "rows": len(rows),
                "sha256": sha256_file(path),
            }
            LOGGER.info("Wrote %d %s embeddings to %s", len(rows), strategy, path)

    chunk_length_plot = plot_chunk_length_distributions(
        chunks_by_strategy,
        figures_dir / "chunk_length_distributions.png",
    )
    semantic_plots = plot_semantic_clusters(
        diagnostics,
        figures_dir / "semantic_clusters",
        max_articles=semantic_diagnostic_articles,
    )

    strategy_summaries = {
        strategy: _strategy_summary(chunks)
        for strategy, chunks in chunks_by_strategy.items()
    }
    summary = {
        "phase": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "ingestion": result.metadata,
        "corpus": {
            "articles_all": len(result.articles),
            "articles_chunkable": len(chunkable),
            "pubmedqa_eval_rows": len(result.eval_records),
            "final_pmids": len(result.selection.final_pmids),
        },
        "chunking": {
            "settings": settings.chunking.model_dump(),
            "strategies": strategy_summaries,
        },
        "embeddings": embedding_summary,
        "files": {
            "chunks": {
                strategy: {
                    "path": str(path),
                    "sha256": sha256_file(path),
                }
                for strategy, path in chunk_paths.items()
            },
            "figures": {
                "chunk_length_distributions": str(chunk_length_plot),
                "semantic_clusters": [str(path) for path in semantic_plots],
            },
        },
    }
    summary_path = tables_dir / "phase1_summary.json"
    write_json(summary_path, summary)
    pd.DataFrame(
        [
            {"strategy": strategy, **values}
            for strategy, values in strategy_summaries.items()
        ]
    ).to_csv(tables_dir / "phase1_chunking_comparison.csv", index=False)
    write_json(
        manifests_dir / "chunk_manifest.json",
        {
            "created_at": summary["created_at"],
            "summary_path": str(summary_path),
            "chunk_files": summary["files"]["chunks"],
            "embedding_files": embedding_summary["files"],
            "embedding_dimension": encoder.dimension,
        },
    )
    LOGGER.info("Phase 1 complete; summary written to %s", summary_path)
    return summary
