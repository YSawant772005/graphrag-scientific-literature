"""Charts for the Phase 4.2 graph-retrieval ablation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sci_graphrag.io import ensure_dir  # noqa: E402

STRATEGY_LABELS = {
    "vector_only": "Vector-only",
    "graph_production": "Graph production",
    "graph_idf_rerank": "IDF rerank",
    "graph_idf": "IDF select+rerank",
    "graph_gate": "Relevance gate",
    "graph_idf_gate": "IDF + gate",
}

STRATEGY_ORDER = tuple(STRATEGY_LABELS)


def _save(figure: plt.Figure, output_path) -> None:
    ensure_dir(output_path.parent)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_metric_comparison(report, metric: str, output_path):
    """Plot one metric for every strategy on the full sample and the holdout."""
    full = report["results"]["full"]["strategies"]
    holdout = report["results"]["holdout"]["strategies"]
    names = [name for name in STRATEGY_ORDER if name in full and name in holdout]
    if not names:
        return None
    positions = np.arange(len(names))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(9, len(names) * 1.5), 5))
    full_values = [float(full[name][metric]) for name in names]
    holdout_values = [float(holdout[name][metric]) for name in names]
    full_bars = axis.bar(positions - width / 2, full_values, width, label="Full 200")
    holdout_bars = axis.bar(positions + width / 2, holdout_values, width, label="Holdout 100")
    axis.bar_label(full_bars, fmt="%.3f", fontsize=7, padding=2)
    axis.bar_label(holdout_bars, fmt="%.3f", fontsize=7, padding=2)
    axis.set_xticks(positions)
    axis.set_xticklabels([STRATEGY_LABELS[name] for name in names], fontsize=8, rotation=15)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.set_title(
        f"{metric.replace('_', ' ').title()} by strategy "
        f"(candidate universe = {report['configuration']['universe_limit']})"
    )
    axis.legend(fontsize=8)
    _save(figure, output_path)
    return output_path


def plot_rank_changes(report, output_path):
    """Stack improved, unchanged, degraded, and missing target ranks on holdout."""
    strategies = report["results"]["holdout"]["strategies"]
    names = [name for name in STRATEGY_ORDER if name in strategies]
    if not names:
        return None
    improved = [strategies[name]["rank_changes"]["improved"] for name in names]
    unchanged = [strategies[name]["rank_changes"]["unchanged"] for name in names]
    degraded = [strategies[name]["rank_changes"]["degraded"] for name in names]
    missing = [strategies[name]["rank_changes"]["both_missing"] for name in names]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(max(9, len(names) * 1.5), 5))
    axis.bar(positions, improved, label="Improved", color="#2a9d8f")
    axis.bar(positions, unchanged, bottom=improved, label="Unchanged", color="#adb5bd")
    axis.bar(
        positions,
        degraded,
        bottom=np.array(improved) + np.array(unchanged),
        label="Degraded",
        color="#e76f51",
    )
    axis.bar(
        positions,
        missing,
        bottom=np.array(improved) + np.array(unchanged) + np.array(degraded),
        label="Missing in both",
        color="#6c757d",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([STRATEGY_LABELS[name] for name in names], fontsize=8, rotation=15)
    axis.set_ylabel("Questions")
    axis.set_title("Target Article rank change versus vector-only (holdout n=100)")
    axis.legend(fontsize=8)
    _save(figure, output_path)
    return output_path


def plot_gate_acceptance(report, output_path):
    """Plot admitted versus rejected graph candidates across development thresholds."""
    grids = report.get("threshold_selection", {}).get("development_grids", {})
    selected = report.get("configuration", {}).get("selected_gate_thresholds", {})
    names = [name for name in ("graph_gate", "graph_idf_gate") if name in grids]
    if not names:
        return None

    figure, axes = plt.subplots(
        1,
        len(names),
        figsize=(max(10, len(names) * 6.5), 5),
        squeeze=False,
    )
    for axis, name in zip(axes[0], names, strict=True):
        grid = grids[name]
        labels = [f"{entry['threshold']:.3f}" for entry in grid]
        accepted = [
            int(round(entry["metrics"]["total_graph_candidates_admitted"])) for entry in grid
        ]
        rejected = [
            int(round(entry["metrics"]["total_graph_candidates_rejected"])) for entry in grid
        ]
        positions = np.arange(len(labels))
        axis.bar(positions, accepted, label="Admitted", color="#2a9d8f")
        axis.bar(positions, rejected, bottom=accepted, label="Rejected", color="#e76f51")
        threshold = selected.get(name)
        if threshold is not None:
            selected_positions = [
                index
                for index, entry in enumerate(grid)
                if abs(float(entry["threshold"]) - float(threshold)) < 1e-12
            ]
            for index in selected_positions:
                axis.axvline(
                    index,
                    color="#264653",
                    linestyle="--",
                    linewidth=1.0,
                    label="Selected threshold",
                )
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=7, rotation=60)
        axis.set_xlabel("Gate threshold (development only)")
        axis.set_ylabel("Graph candidates")
        axis.set_title(f"{STRATEGY_LABELS[name]}: selected = {threshold}", fontsize=10)
        axis.legend(fontsize=8)
    figure.suptitle("Relevance-gate decisions across development thresholds")
    _save(figure, output_path)
    return output_path


def plot_development_vs_holdout(report, output_path):
    """Compare MRR and Recall@10 on development and holdout for every strategy."""
    development = report["results"]["development"]["strategies"]
    holdout = report["results"]["holdout"]["strategies"]
    names = [name for name in STRATEGY_ORDER if name in development and name in holdout]
    if not names:
        return None
    positions = np.arange(len(names))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(9, len(names) * 1.6), 5))
    for index, (split, section) in enumerate((("Development", development), ("Holdout", holdout))):
        values = [float(section[name]["mrr"]) for name in names]
        offset = (index - 0.5) * width
        bars = axis.bar(positions + offset, values, width, label=f"{split} MRR")
        axis.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    axis.set_xticks(positions)
    axis.set_xticklabels([STRATEGY_LABELS[name] for name in names], fontsize=8, rotation=15)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("MRR")
    axis.set_title("Development versus holdout MRR (threshold selected on development only)")
    axis.legend(fontsize=8)
    _save(figure, output_path)
    return output_path


__all__ = [
    "STRATEGY_LABELS",
    "STRATEGY_ORDER",
    "plot_development_vs_holdout",
    "plot_gate_acceptance",
    "plot_metric_comparison",
    "plot_rank_changes",
]
