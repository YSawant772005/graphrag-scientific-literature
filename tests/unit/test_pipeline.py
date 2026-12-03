"""Unit test for Phase 1 orchestration with a deterministic fake encoder."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from sci_graphrag.config import reload_settings
from sci_graphrag.ingestion import IngestionResult
from sci_graphrag.ingestion.models import PubMedQARecord
from sci_graphrag.pipeline import run_phase1


class FakeEncoder:
    dimension = 384

    def __init__(self, settings: Any) -> None:
        self.model_name = settings.embedding.model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = np.zeros(384, dtype=np.float32)
            if text.startswith("Alpha"):
                vector[0] = 1.0
            elif text.startswith("Zeta"):
                vector[1] = 1.0
            elif text.startswith("Delta"):
                vector[2] = 1.0
            else:
                vector[3] = 1.0
            rows.append(vector)
        return np.asarray(rows, dtype=np.float32)

    def encode_chunks(self, chunks: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": chunk.chunk_id,
                "article_id": chunk.article_id,
                "strategy": chunk.strategy,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "embedding": [0.1] * 384,
            }
            for chunk in chunks
        ]


def test_run_phase1_writes_chunks_embeddings_and_figures(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GRAPHRAG_PATHS__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GRAPHRAG_PATHS__REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("GRAPHRAG_CHUNKING__FIXED_MAX_TOKENS", "4")
    monkeypatch.setenv("GRAPHRAG_CHUNKING__SENTENCE_MAX_TOKENS", "100")
    monkeypatch.setenv("GRAPHRAG_CHUNKING__SEMANTIC_MAX_TOKENS", "6")
    settings = reload_settings()
    monkeypatch.setattr("sci_graphrag.pipeline.SentenceTransformerEncoder", FakeEncoder)

    articles = (
        SimpleNamespace(
            pmid=1,
            abstract="Alpha beta gamma. Zeta delta epsilon.",
            has_abstract=True,
            retraction_flag=False,
        ),
        SimpleNamespace(
            pmid=2,
            abstract="Alpha zeta theta. Delta epsilon gamma.",
            has_abstract=True,
            retraction_flag=False,
        ),
    )
    ingestion = IngestionResult(
        articles=articles,  # type: ignore[arg-type]
        eval_records=(
            PubMedQARecord(
                pubid=1,
                question="EVAL_ONLY_QUESTION",
                long_answer="EVAL_ONLY_LONG_ANSWER",
                final_decision="EVAL_ONLY_DECISION",
                context={"labels": ["EVAL_ONLY_CONTEXT_LABEL"]},
            ),
        ),
        selection=SimpleNamespace(final_pmids=(1, 2)),  # type: ignore[arg-type]
        fetch_reports=(),
        metadata={"validation": {"articles_all_count": 2}},
        paths={},
    )

    summary = run_phase1(
        settings,
        ingestion=ingestion,
        semantic_diagnostic_articles=1,
    )

    assert summary["chunking"]["strategies"]["fixed"]["chunk_count"] > 0
    assert summary["chunking"]["strategies"]["sentence"]["chunk_count"] > 0
    assert summary["chunking"]["strategies"]["semantic"]["chunk_count"] > 0
    assert summary["embeddings"]["actual_dimension"] == 384
    assert set(summary["embeddings"]["files"]) == {"fixed", "sentence", "semantic"}

    data_dir = tmp_path / "data"
    for strategy in ("fixed", "sentence", "semantic"):
        assert (data_dir / "chunks" / f"chunks_{strategy}.jsonl").is_file()
        assert (data_dir / "embeddings" / f"embeddings_{strategy}.jsonl").is_file()
    assert (tmp_path / "reports" / "figures" / "chunk_length_distributions.png").is_file()
    assert (tmp_path / "reports" / "tables" / "phase1_summary.json").is_file()
    assert (data_dir / "manifests" / "chunk_manifest.json").is_file()
    retrieval_artifacts = [
        (data_dir / "chunks" / f"chunks_{strategy}.jsonl").read_text(encoding="utf-8")
        + (data_dir / "embeddings" / f"embeddings_{strategy}.jsonl").read_text(
            encoding="utf-8"
        )
        for strategy in ("fixed", "sentence", "semantic")
    ]
    for artifact in retrieval_artifacts:
        assert "EVAL_ONLY_QUESTION" not in artifact
        assert "EVAL_ONLY_LONG_ANSWER" not in artifact
        assert "EVAL_ONLY_DECISION" not in artifact
        assert "EVAL_ONLY_CONTEXT_LABEL" not in artifact
