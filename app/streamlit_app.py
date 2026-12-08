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
from app.components.graph_explorer import render_graph_explorer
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
    clear_results,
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
  .block-container {
      padding-top: 1.4rem;
      padding-bottom: 2.5rem;
      max-width: 1380px;
  }
  [data-testid="stSidebar"] {
      background: #0F172A;
      border-right: 1px solid #1E293B;
  }
  [data-testid="stSidebar"] * {
      color: #E2E8F0;
  }
  [data-testid="stSidebar"] .stCaption,
  [data-testid="stSidebar"] small {
      color: #94A3B8 !important;
  }
  .sg-hero {
      background: linear-gradient(135deg, #0F172A 0%, #13213C 60%, #0F293A 100%);
      border: 1px solid #1E293B;
      border-radius: 14px;
      padding: 1.25rem 1.5rem;
      margin-bottom: 1rem;
  }
  .sg-hero-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 0.5rem;
  }
  .sg-badge {
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      color: #38BDF8;
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      padding: 0.2rem 0.6rem;
      border-radius: 999px;
  }
  .sg-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
  }
  .sg-pill {
      font-size: 0.75rem;
      color: #CBD5E1;
      background: rgba(30, 41, 59, 0.9);
      border: 1px solid #334155;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
  }
  .sg-hero-title {
      margin: 0.1rem 0 0.35rem 0;
      font-size: 1.85rem;
      font-weight: 700;
      color: #F8FAFC !important;
      line-height: 1.2;
  }
  .sg-hero-sub {
      margin: 0;
      font-size: 0.95rem;
      color: #CBD5E1;
  }
  .sg-feature-card {
      background: #0F172A;
      border: 1px solid #1E293B;
      border-radius: 12px;
      padding: 1rem 1.15rem;
      height: 100%;
  }
  .sg-feature-card h4 {
      margin: 0 0 0.35rem 0;
      color: #F8FAFC !important;
      font-size: 1rem;
  }
  .sg-feature-card p {
      margin: 0;
      color: #94A3B8;
      font-size: 0.88rem;
      line-height: 1.45;
  }
  [data-testid="stMetric"] {
      background: #0F172A;
      border: 1px solid #1E293B;
      border-radius: 10px;
      padding: 0.65rem 0.85rem;
  }
  [data-testid="stMetricValue"] {
      font-size: 1.25rem;
      color: #F8FAFC;
  }
  [data-testid="stMetricLabel"] {
      color: #94A3B8;
      font-size: 0.78rem;
  }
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


def _graph_service() -> GraphService | None:
    """Return the read-only graph service, or ``None`` when Neo4j is unavailable."""
    try:
        return GraphService(_cached_runtime().connection)
    except Exception:
        LOGGER.exception("Could not create the knowledge-graph service.")
        return None


def _generation_disabled(settings: Settings) -> GenerationOutcome:
    return GenerationOutcome(
        answer=None,
        provider_available=True,
        message=(
            "Answer generation was disabled for this search. Retrieved evidence is shown "
            "on the right and can be used to generate an answer at any time."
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
        with st.spinner("Generating and verifying claims against retrieved evidence…"):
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


def _render_onboarding(settings: Settings) -> None:
    st.caption(
        "Enter a biomedical research question above (or choose an example under Options) "
        "to retrieve PubMed abstracts, verify factual claims, and view the knowledge graph."
    )
    if st.checkbox(
        "Explore the knowledge graph without a question",
        key="show_graph_explorer",
        help=(
            "Search bounded Article, Chunk, and Entity neighbourhoods directly. "
            "No question, retrieval, or answer generation is required."
        ),
    ):
        render_graph_explorer(_graph_service())


def _render_decomposition_notice(
    decomposition: QueryDecompositionResult | None,
    retrieval: RetrievalOutcome,
) -> None:
    if decomposition is None:
        return
    if decomposition.used:
        with st.expander(
            f"Query decomposed into {len(decomposition.subquestions)} subquestions",
            expanded=False,
        ):
            for subquestion in decomposition.subquestions:
                st.markdown(f"- {subquestion}")
    elif st.session_state.get("decompose_query"):
        if "judged that" not in decomposition.message:
            st.warning(decomposition.message)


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

    with st.sidebar:
        options = render_retrieval_configuration()
        st.divider()
        render_service_status(_current_neo4j_status(settings), _current_provider_status(settings))
        st.divider()
        history_slot = st.empty()
        with st.expander("About & system limits", expanded=False):
            render_about(settings)

    render_header(settings.app.name)

    submission = render_query_form()
    if submission is not None:
        _run_search(settings, submission, options)

    with history_slot.container():
        render_search_history(st.session_state)

    retrieval = st.session_state.get("retrieval_outcome")
    generation = st.session_state.get("generation_outcome")

    if st.session_state.get("search_error"):
        st.error(st.session_state["search_error"])

    if retrieval is None:
        _render_onboarding(settings)
        return

    top_bar = st.columns([6.0, 1.0])
    top_bar[0].caption(
        f"Showing {len(retrieval.chunks)} retrieved passage(s) across "
        f"{retrieval.article_count} article(s) ({retrieval.elapsed_seconds:.2f}s)"
    )
    top_bar[1].button(
        "Clear",
        width="stretch",
        help="Reset current results",
        on_click=clear_results,
        args=(st.session_state,),
    )

    decomposition = st.session_state.get("decomposition_result")
    _render_decomposition_notice(decomposition, retrieval)

    subgraph = st.session_state.get("graph_subgraph")
    comparison = st.session_state.get("retrieval_comparison")

    left_col, right_col = st.columns([1.1, 1.0], gap="large")
    with left_col:
        retry_generation = render_answer(generation, retrieval, subgraph)
        if retry_generation and retrieval is not None:
            with st.spinner("Generating and verifying claims against retrieved evidence…"):
                generation = _generate_answer(
                    settings,
                    st.session_state.get("last_query") or st.session_state.get("question_text", ""),
                    retrieval,
                    subgraph,
                )
                store_generation_outcome(st.session_state, generation)
            st.rerun()

    with right_col:
        tabs = st.tabs(
            [
                f"📄 Sources & Passages ({len(retrieval.chunks)})",
                "🕸️ Knowledge Graph",
            ]
        )
        with tabs[0]:
            render_evidence(retrieval, comparison, subgraph)
        with tabs[1]:
            render_graph_panel(
                subgraph,
                st.session_state.get("graph_error"),
                retrieval,
                graph_service=_graph_service(),
            )


if __name__ == "__main__":
    main()
