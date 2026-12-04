"""Tests for provider-independent search fallback in the Streamlit coordinator."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app import streamlit_app
from app.components.query_form import QuerySubmission
from app.services.graph_service import GraphSubgraph
from app.services.query_decomposition import QueryDecompositionUnavailable
from app.services.retrieval_service import RetrievalOptions
from sci_graphrag.config import get_settings
from tests.app.helpers import make_chunk, make_result


def test_unavailable_decomposition_falls_back_to_original_query_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = make_chunk("original-result")
    retrieval_calls: list[tuple[str, int, bool]] = []

    class FakeRetriever:
        def retrieve(self, query: str, top_k: int, expand_graph: bool):
            retrieval_calls.append((query, top_k, expand_graph))
            return make_result([chunk])

    class FakeDecomposer:
        def __init__(self, _settings) -> None:
            pass

        def decompose(self, _question: str):
            raise QueryDecompositionUnavailable("configured provider is unavailable")

    runtime = SimpleNamespace(retriever=FakeRetriever(), connection=object())
    state: dict[str, object] = {}
    monkeypatch.setattr(streamlit_app, "ProviderBackedQueryDecomposer", FakeDecomposer)
    monkeypatch.setattr(streamlit_app, "_cached_runtime", lambda: runtime)
    monkeypatch.setattr(
        streamlit_app,
        "GraphService",
        lambda _connection: SimpleNamespace(
            fetch_subgraph=lambda *_args, **_kwargs: GraphSubgraph()
        ),
    )
    monkeypatch.setattr(streamlit_app.st, "session_state", state)
    monkeypatch.setattr(streamlit_app.st, "spinner", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(streamlit_app.st, "error", lambda *_args, **_kwargs: None)

    streamlit_app._run_search(
        get_settings(),
        QuerySubmission(
            query="original scientific question",
            generate_answer=False,
            decompose_query=True,
        ),
        RetrievalOptions(),
    )

    assert retrieval_calls == [("original scientific question", 5, False)]
    assert state["retrieval_outcome"].chunks == (chunk,)
    assert state["decomposition_result"].used is False
    assert "unavailable" in state["decomposition_result"].message
