"""Phase 4 evaluation charts, generated only when data is available."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sci_graphrag.io import ensure_dir  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _metric_labels(k_values: Sequence[int]) -> list[tuple[str, str]]:
    return [(f"recall_at_{k}", f"Recall@{k}") for k in k_values] + [("mrr", "MRR")]


def _plot_grouped_bars(
    entries: Sequence[tuple[str, Mapping[str, Any]]],
    metrics: Sequence[tuple[str, str]],
    *,
    title: str,
    ylabel: str,
    output_path: Path,
) -> Path:
    ensure_dir(output_path.parent)
    labels = [label for label, _ in entries]
    positions = np.arange(len(entries))
    width = 0.8 / max(len(metrics), 1)
    figure, axis = plt.subplots(figsize=(max(8, len(entries) * 1.5), 5))
    for index, (key, label) in enumerate(metrics):
        values = [
            float(aggregate.get(key)) if aggregate.get(key) is not None else 0.0
            for _, aggregate in entries
        ]
        offset = (index - (len(metrics) - 1) / 2.0) * width
        bars = axis.bar(positions + offset, values, width, label=label)
        axis.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_retrieval_metrics(report: Mapping[str, Any], output_path: Path) -> Path | None:
    """Plot Recall@k and MRR for every available retrieval configuration."""
    retrieval = report.get("retrieval", {})
    k_values = retrieval.get("k_values", [])
    entries: list[tuple[str, Mapping[str, Any]]] = []
    strategies = retrieval.get("strategies", {})
    for strategy in ("fixed", "sentence", "semantic"):
        section = strategies.get(strategy)
        if not section or not section.get("vector_only"):
            continue
        entries.append((f"{strategy}\nexact vector", section["vector_only"]))
    neo4j = retrieval.get("neo4j", {})
    if neo4j.get("available"):
        if neo4j.get("vector_only"):
            entries.append(("semantic\nNeo4j vector", neo4j["vector_only"]))
        if neo4j.get("graph_expanded"):
            entries.append(("semantic\ngraph-expanded", neo4j["graph_expanded"]))
    if not entries:
        LOGGER.warning("No retrieval metrics available; skipping retrieval chart.")
        return None
    return _plot_grouped_bars(
        entries,
        _metric_labels(k_values),
        title=(
            "Retrieval comparison on seeded PubMedQA questions "
            f"(n={report.get('dataset', {}).get('sampled_count', 'n/a')})"
        ),
        ylabel="Score",
        output_path=output_path,
    )


def plot_chunking_comparison(report: Mapping[str, Any], output_path: Path) -> Path | None:
    """Plot only the three offline chunking strategies against each other."""
    retrieval = report.get("retrieval", {})
    k_values = retrieval.get("k_values", [])
    strategies = retrieval.get("strategies", {})
    entries = [
        (strategy, strategies[strategy]["vector_only"])
        for strategy in ("fixed", "sentence", "semantic")
        if strategies.get(strategy, {}).get("vector_only")
    ]
    if len(entries) < 2:
        LOGGER.warning("Fewer than two chunking strategies available; skipping chart.")
        return None
    return _plot_grouped_bars(
        entries,
        _metric_labels(k_values),
        title="Chunking strategy comparison (exact vector retrieval)",
        ylabel="Score",
        output_path=output_path,
    )


def _mode_mean(
    per_prediction: Sequence[Mapping[str, Any]],
    mode: str,
    key: str,
) -> float | None:
    values = [
        float(item[key])
        for item in per_prediction
        if item.get("mode") == mode and item.get(key) is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def plot_generation_comparison(
    report: Mapping[str, Any],
    output_path: Path,
) -> Path | None:
    """Plot ROUGE-L and BERTScore only when real generated answers were scored."""
    generation = report.get("generation", {})
    if not generation.get("evaluated"):
        LOGGER.info("Generation metrics are unavailable; skipping generation chart.")
        return None
    per_prediction = generation.get("per_prediction", [])
    modes = sorted({str(item.get("mode")) for item in per_prediction})
    entries: list[tuple[str, dict[str, Any]]] = []
    metrics: list[tuple[str, str]] = []
    if any(item.get("rouge_l") is not None for item in per_prediction):
        metrics.append(("rouge_l", "ROUGE-L"))
    if any(item.get("bertscore_f1") is not None for item in per_prediction):
        metrics.append(("bertscore_f1", "BERTScore F1"))
    if not metrics:
        LOGGER.warning("No generation metric values available; skipping chart.")
        return None
    for mode in modes:
        aggregate = {key: _mode_mean(per_prediction, mode, key) for key, _ in metrics}
        if any(value is not None for value in aggregate.values()):
            entries.append((mode, aggregate))
    if not entries:
        return None
    return _plot_grouped_bars(
        entries,
        metrics,
        title="Generation quality on seeded PubMedQA questions",
        ylabel="Score",
        output_path=output_path,
    )
