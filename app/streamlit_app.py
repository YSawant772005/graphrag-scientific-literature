"""GraphRAG for Scientific Literature — Streamlit application entry point.

Run from the repository root:

    streamlit run app/streamlit_app.py

The UI is a thin layer over the existing retrieval, generation, and Neo4j components.
It does not change production ranking, rebuild the graph, or generate fabricated answers.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.about import render_about
from app.components.answer_panel import render_answer
from app.components.evidence_panel import render_evidence
from app.components.graph_panel import render_graph_panel
from app.components.header import render_header
from app.components.history_panel import render_search_history
from app.components.query_form import (
    QuerySubmission,
    render_query_form,
    render_retrieval_configuration,
)
from app.components.status import render_service_status
from app.services.generation_service import (
    GenerationError,
    GenerationOutcome,
    GenerationService,
    ProviderStatus,
    check_provider_availability,
    provider_endpoint,
    provider_model,
)
from app.services.graph_service import GraphService, GraphServiceError, GraphSubgraph
from app.services.query_decomposition import (
    ProviderBackedQueryDecomposer,
    QueryDecompositionError,
    QueryDecompositionResult,
    QueryDecompositionUnavailable,
)
from app.services.retrieval_service import (
    MAX_QUERY_LENGTH,
    RetrievalComparison,
    RetrievalOptions,
    RetrievalOutcome,
    RetrievalService,
    RetrievalServiceError,
    merge_retrieval_outcomes,
)
from app.services.runtime import AppRuntime, Neo4jStatus, create_runtime, probe_neo4j
from app.utils.config import AppConfigurationError, load_settings, safe_endpoint
from app.utils.formatting import article_titles_from_subgraph
from app.utils.state import (
    ensure_session_state,
    store_generation_outcome,
    store_search_error,
    store_search_results,
)
from sci_graphrag.config import Settings
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.logging import configure_logging

LOGGER = logging.getLogger(__name__)
PAGE_TITLE = "GraphRAG for Scientific Literature"

_CSS = """
<style>
  .block-container { padding-top: 1.8rem; padding-bottom: 3rem; }
  [data-testid="stSidebar"] { background: #f6f8fa; border-right: 1px solid #e6e9ed; }
  h1, h2, h3 { color: #1f2933; }
  [data-testid="stMetricValue"] { font-size: 1.35rem; }
  [data-testid="stMetricLabel"] { color: #52606d; }
</style>
"""


@st.cache_resource(show_spinner=False)
def _cached_runtime() -> AppRuntime:
    """Create one verified retriever/connection pair per Streamlit process."""
    return create_runtime(load_settings())


@st.cache_data(ttl=30, show_spinner=False)
def _cached_neo4j_status(uri: str, database: str) -> tuple[bool, str]:
    """Cache the fast, TCP-only Neo4j reachability hint for 30 seconds."""
    settings = load_settings()
    graph = settings.graph.model_copy(update={"uri": uri, "database": database})
    status = probe_neo4j(settings.model_copy(update={"graph": graph}))
    return status.available, status.message


@st.cache_data(ttl=30, show_spinner=False)
def _cached_provider_status(
    provider: str,
    endpoint: str,
    has_api_key: bool,
    model: str,
) -> tuple[bool, str]:
    """Cache the non-generating provider reachability hint for 30 seconds."""
    settings = load_settings()
    model_fields = {
        "ollama": "ollama_model",
        "openai": "openai_model",
        "tgi": "tgi_model",
    }
    endpoint_fields = {
        "ollama": "ollama_base_url",
        "openai": "openai_base_url",
        "tgi": "tgi_base_url",
    }
    llm_updates = {
        "provider": provider,
        "api_key": settings.llm.api_key if has_api_key else None,
    }
    if provider in model_fields and provider in endpoint_fields:
        llm_updates[model_fields[provider]] = model
        llm_updates[endpoint_fields[provider]] = endpoint
    status = check_provider_availability(
        settings.model_copy(update={"llm": settings.llm.model_copy(update=llm_updates)})
    )
    return status.available, status.message


def _current_neo4j_status(settings: Settings) -> Neo4jStatus:
    available, message = _cached_neo4j_status(
        safe_endpoint(settings.graph.uri),
        settings.graph.database,
    )
    return Neo4jStatus(
        available=available,
        endpoint=safe_endpoint(settings.graph.uri),
        message=message,
    )


def _current_provider_status(settings: Settings) -> ProviderStatus:
    available, message = _cached_provider_status(
        settings.llm.provider,
        safe_endpoint(provider_endpoint(settings)),
        settings.llm.api_key is not None,
        provider_model(settings),
    )
    return ProviderStatus(
        available=available,
        provider=settings.llm.provider,
        model=provider_model(settings),
        endpoint=safe_endpoint(provider_endpoint(settings)),
        message=message,
    )


def _generation_disabled(settings: Settings) -> GenerationOutcome:
    return GenerationOutcome(
        answer=None,
        provider_available=True,
        message=(
            "Answer generation was disabled for this search. Retrieved evidence is shown "
            "below and can be used to request an answer later."
        ),
        provider=settings.llm.provider,
        model=provider_model(settings),
        attempted=False,
    )


def _generate_answer(
    settings: Settings,
    question: str,
    retrieval: RetrievalOutcome,
    subgraph: GraphSubgraph | None = None,
) -> GenerationOutcome:
    service = GenerationService(settings)
    return service.generate(
        question,
        retrieval.chunks,
        article_titles=article_titles_from_subgraph(subgraph),
    )


def _run_search(
    settings: Settings,
    submission: QuerySubmission,
    options: RetrievalOptions,
) -> None:
    if not submission.query.strip():
        message = "Enter a non-empty scientific question."
        store_search_error(st.session_state, message)
        st.error(message)
        return
    if len(submission.query.strip()) > MAX_QUERY_LENGTH:
        message = f"The question must be {MAX_QUERY_LENGTH:,} characters or fewer."
        store_search_error(st.session_state, message)
        st.error(message)
        return

    comparison: RetrievalComparison | None = None
    decomposition: QueryDecompositionResult | None = None
    if submission.decompose_query:
        try:
            decomposition = ProviderBackedQueryDecomposer(settings).decompose(submission.query)
        except QueryDecompositionUnavailable as exc:
            decomposition = QueryDecompositionResult(
                original_question=submission.query,
                used=False,
                subquestions=(),
                message=str(exc),
            )
        except (GenerationError, QueryDecompositionError):
            LOGGER.error("Configured provider could not decompose the question.")
            decomposition = QueryDecompositionResult(
                original_question=submission.query,
                used=False,
                subquestions=(),
                message=(
                    "Query decomposition failed. The original question will be searched "
                    "without decomposition."
                ),
            )
    queries = [submission.query]
    if decomposition is not None and decomposition.used:
        queries.extend(decomposition.subquestions)

    try:
        runtime = _cached_runtime()
        retrieval_service = RetrievalService(runtime.retriever)
        if submission.compare_strategies:
            query_comparisons = [
                retrieval_service.compare(query, top_k=options.top_k) for query in queries
            ]
            comparison = RetrievalComparison(
                vector_only=merge_retrieval_outcomes(
                    [item.vector_only for item in query_comparisons],
                    original_query=submission.query,
                    options=RetrievalOptions(mode="vector", top_k=options.top_k),
                ),
                graph_expanded=merge_retrieval_outcomes(
                    [item.graph_expanded for item in query_comparisons],
                    original_query=submission.query,
                    options=RetrievalOptions(mode="graph", top_k=options.top_k),
                ),
            )
            retrieval = comparison.selected(options.mode)
        else:
            query_outcomes = [retrieval_service.search(query, options) for query in queries]
            retrieval = merge_retrieval_outcomes(
                query_outcomes,
                original_query=submission.query,
                options=options,
            )
    except RetrievalServiceError as exc:
        if isinstance(exc.__cause__, Neo4jConnectionError):
            cached_runtime = _cached_runtime()
            cached_runtime.close()
            _cached_runtime.clear()
        store_search_error(st.session_state, str(exc))
        st.error(str(exc))
        return
    except Neo4jConnectionError:
        LOGGER.exception("Application retrieval failed.")
        _cached_runtime.clear()
        message = (
            "Neo4j is unavailable. Check that the database is running and credentials are "
            "configured. Retrieved evidence cannot be shown without the graph database."
        )
        store_search_error(st.session_state, message)
        st.error(message)
        return
    except Exception:
        LOGGER.exception("Unexpected application retrieval failure.")
        message = "Retrieval failed unexpectedly. Check the application logs for details."
        store_search_error(st.session_state, message)
        st.error(message)
        return

    subgraph = None
    graph_error = None
    try:
        with st.spinner("Loading the query-scoped knowledge graph…"):
            chunk_ids = list(
                dict.fromkeys(
                    chunk.chunk_id
                    for outcome in (
                        (comparison.vector_only, comparison.graph_expanded)
                        if comparison is not None
                        else (retrieval,)
                    )
                    for chunk in outcome.chunks
                )
            )[:50]
            subgraph = GraphService(runtime.connection).fetch_subgraph(
                chunk_ids,
                max_entities=60,
            )
    except GraphServiceError as exc:
        graph_error = str(exc)
    except Exception:
        LOGGER.exception("Graph visualisation failed.")
        graph_error = "The knowledge-graph view could not be loaded for this result."

    if submission.generate_answer:
        with st.spinner("Generating an evidence-grounded answer…"):
            generation = _generate_answer(settings, submission.query, retrieval, subgraph)
    else:
        generation = _generation_disabled(settings)

    store_search_results(
        st.session_state,
        query=submission.query,
        options=options,
        retrieval=retrieval,
        generation=generation,
        subgraph=subgraph,
        graph_error=graph_error,
        comparison=comparison,
        decomposition=decomposition,
    )


def main() -> None:
    """Render the application."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CSS, unsafe_allow_html=True)

    try:
        settings = load_settings()
    except AppConfigurationError as exc:
        st.error(str(exc))
        return
    configure_logging(settings)
    ensure_session_state(st.session_state)

    render_header(settings.app.name)
    render_search_history(st.session_state)

    with st.sidebar:
        options = render_retrieval_configuration()
        st.divider()
        render_service_status(_current_neo4j_status(settings), _current_provider_status(settings))
        st.divider()
        st.caption(
            "This demo reads the existing Neo4j graph and Phase 1 artifacts. It does not "
            "rebuild the graph, regenerate embeddings, or alter production ranking weights."
        )

    submission = render_query_form()
    if submission is not None:
        _run_search(settings, submission, options)

    retrieval = st.session_state.get("retrieval_outcome")
    generation = st.session_state.get("generation_outcome")

    if st.session_state.get("search_error"):
        st.error(st.session_state["search_error"])

    subgraph = st.session_state.get("graph_subgraph")
    retry_generation = render_answer(generation, retrieval, subgraph)
    if retry_generation and retrieval is not None:
        with st.spinner("Generating an evidence-grounded answer…"):
            generation = _generate_answer(
                settings,
                st.session_state.get("last_query") or st.session_state.get("question_text", ""),
                retrieval,
                subgraph,
            )
            store_generation_outcome(st.session_state, generation)
        st.rerun()

    comparison = st.session_state.get("retrieval_comparison")
    decomposition = st.session_state.get("decomposition_result")
    if decomposition is not None:
        if decomposition.used:
            st.info(
                f"Query decomposition used: the original question plus "
                f"{len(decomposition.subquestions)} validated subquestions were searched. "
                "This workflow is experimental; no improvement claim is made."
            )
            with st.expander("Inspect decomposition inputs and merged evidence summary"):
                st.markdown("**Original question**")
                st.text(decomposition.original_question)
                st.markdown("**Validated subquestions**")
                for subquestion in decomposition.subquestions:
                    st.text(f"• {subquestion}")
                if retrieval is not None:
                    st.caption(
                        f"Merged result: {len(retrieval.chunks)} unique chunk(s) across "
                        f"{retrieval.article_count} article(s) "
                        f"({retrieval.duplicates_removed} duplicate(s) removed)."
                    )
        elif st.session_state.get("decompose_query"):
            if "judged that" in decomposition.message:
                st.caption(decomposition.message)
            else:
                st.warning(decomposition.message)
    render_evidence(retrieval, comparison, subgraph)
    render_graph_panel(
        subgraph,
        st.session_state.get("graph_error"),
        retrieval,
    )
    render_about(settings)

    st.divider()
    st.caption(
        "Data provenance: Phase 1 PubMed corpus · Phase 2 Neo4j knowledge graph · "
        "Phase 3 retrieval and evidence-grounded generation · Phase 4 evaluation. "
        "PubMedQA reference answers are never used by retrieval or generation."
    )


if __name__ == "__main__":
    main()
