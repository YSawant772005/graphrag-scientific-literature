"""Phase 1 diagnostic visualizations for chunking and semantic clusters."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from sci_graphrag.io import ensure_dir  # noqa: E402

LOGGER = logging.getLogger(__name__)


def plot_chunk_length_distributions(
    chunks_by_strategy: Mapping[str, Sequence[Any]],
    output_path: Path,
) -> Path:
    """Plot token-count distributions for all chunking strategies."""
    ensure_dir(output_path.parent)
    strategies = list(chunks_by_strategy)
    data = [
        [chunk.token_count for chunk in chunks_by_strategy[strategy]]
        for strategy in strategies
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    if any(data):
        axis.hist(data, bins=30, alpha=0.55, label=strategies)
        axis.legend()
    axis.set_title("Chunk token-count distributions")
    axis.set_xlabel("Whitespace tokens per chunk")
    axis.set_ylabel("Chunk count")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_semantic_clusters(
    diagnostics: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    max_articles: int = 5,
    max_points_per_article: int = 400,
) -> list[Path]:
    """Create per-article PCA scatter plots of sentence clusters."""
    ensure_dir(output_dir)
    by_article: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in diagnostics:
        by_article[str(row["article_id"])].append(row)

    output_paths: list[Path] = []
    selected = 0
    for article_id, rows in by_article.items():
        if selected >= max_articles:
            break
        rows = rows[:max_points_per_article]
        if len(rows) < 2:
            continue
        matrix = np.asarray([row["embedding"] for row in rows], dtype=float)
        labels = np.asarray([int(row["cluster_label"]) for row in rows])
        if matrix.ndim != 2 or matrix.shape[0] != len(rows):
            continue
        components = min(2, matrix.shape[0], matrix.shape[1])
        if components < 2:
            continue
        projected = PCA(n_components=2, random_state=0).fit_transform(matrix)
        figure, axis = plt.subplots(figsize=(7, 5))
        unique_labels = sorted(set(labels.tolist()))
        color_map = plt.get_cmap("tab10")
        for color_index, label in enumerate(unique_labels):
            mask = labels == label
            color = "0.65" if label == -1 else color_map(color_index % 10)
            axis.scatter(
                projected[mask, 0],
                projected[mask, 1],
                label="noise (-1)" if label == -1 else f"cluster {label}",
                color=color,
                s=28,
                alpha=0.85,
            )
        axis.set_title(f"Semantic sentence clusters — PMID {article_id}")
        axis.set_xlabel("PCA 1")
        axis.set_ylabel("PCA 2")
        axis.legend(fontsize=7, loc="best")
        figure.tight_layout()
        output_path = output_dir / f"semantic_clusters_article_{article_id}.png"
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
        output_paths.append(output_path)
        selected += 1
    LOGGER.info("Wrote %d semantic cluster visualization(s)", len(output_paths))
    return output_paths
