"""Tests for safe provider gating in the live-generation smoke command."""

from __future__ import annotations

import json

import pytest

from sci_graphrag.config import get_settings
from scripts import run_live_generation_smoke
from tests.app.helpers import make_chunk, make_result


def test_smoke_command_skips_without_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = get_settings()
    unavailable = type(
        "ProviderStatusStub",
        (),
        {
            "available": False,
            "provider": "ollama",
            "model": "llama3.1",
            "message": "provider is not reachable",
        },
    )()
    monkeypatch.setattr(run_live_generation_smoke, "get_settings", lambda: settings)
    monkeypatch.setattr(
        run_live_generation_smoke,
        "check_provider_availability",
        lambda _settings: unavailable,
    )
    monkeypatch.setattr(
        run_live_generation_smoke,
        "create_runtime",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Runtime must not be created without an available provider.")
        ),
    )

    exit_code = run_live_generation_smoke.main()
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert report["status"] == "skipped_provider_unavailable"
    assert report["questions_attempted"] == 0
    assert report["successful_generations"] == 0


def test_live_smoke_samples_only_questions_from_phase4_artifact(tmp_path) -> None:
    records = [
        {
            "article_id": f"pmid:{index}",
            "question": f"Scientific question {index}?",
            "reference_answer": f"private reference {index}",
        }
        for index in range(1, 6)
    ]
    dataset_path = tmp_path / "phase4_eval_dataset.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    settings = get_settings()
    settings.paths.evaluation_dir = tmp_path
    article_ids = ("pmid:1", "pmid:4")

    sample = run_live_generation_smoke.load_evaluation_questions(
        settings,
        article_ids=article_ids,
    )

    assert sample == run_live_generation_smoke.load_evaluation_questions(
        settings,
        article_ids=article_ids,
    )
    assert tuple(article_id for article_id, _ in sample) == article_ids
    assert all("private reference" not in question for _, question in sample)


def test_live_smoke_merges_original_and_decomposed_retrieval(monkeypatch) -> None:
    question = "How does treatment affect adult cardiovascular outcomes?"
    subquestions = (
        "How does treatment affect adult cardiovascular mortality?",
        "How does treatment affect adult cardiovascular events?",
    )
    first = make_chunk("chunk-a")
    shared = make_chunk("chunk-b", article_id="40000002")
    duplicate = make_chunk("chunk-b", article_id="40000002", rerank=0.01)
    last = make_chunk("chunk-c", article_id="40000003")
    calls: list[str] = []

    class FakeDecomposer:
        def decompose(self, original_question):
            assert original_question == question
            return run_live_generation_smoke.QueryDecompositionResult(
                original_question=question,
                used=True,
                subquestions=subquestions,
                message="decomposed",
            )

    class FakeRetriever:
        def retrieve(self, query, top_k=5, expand_graph=True):
            calls.append(query)
            chunks = {
                question: [first, shared],
                subquestions[0]: [duplicate],
                subquestions[1]: [last],
            }[query]
            return make_result(chunks, query=query)

    monkeypatch.setattr(
        run_live_generation_smoke,
        "ProviderBackedQueryDecomposer",
        lambda _settings: FakeDecomposer(),
    )
    options = run_live_generation_smoke.RetrievalOptions(mode="vector", top_k=5)

    merged, decomposition, error, _ = run_live_generation_smoke._decompose_and_retrieve(
        question,
        run_live_generation_smoke.RetrievalService(FakeRetriever()),
        options,
        get_settings(),
    )

    assert calls == [question, *subquestions]
    assert decomposition is not None and decomposition.used
    assert error is None
    assert [chunk.chunk_id for chunk in merged.chunks] == ["chunk-a", "chunk-b", "chunk-c"]
    assert merged.duplicates_removed == 1
