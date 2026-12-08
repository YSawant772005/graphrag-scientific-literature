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
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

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
from app.services.generation_service import (
    GenerationOutcome,
    GenerationService,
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
from app.services.runtime import AppRuntime, create_runtime
from app.utils.config import AppConfigurationError, load_settings
from app.utils.formatting import article_titles_from_subgraph
from app.utils.state import (
    clear_results,
    ensure_session_state,
    store_generation_outcome,
    store_search_error,
    store_search_results,
)
from sci_graphrag.config import Settings
from sci_graphrag.generation import GenerationError
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.logging import configure_logging

LOGGER = logging.getLogger(__name__)
PAGE_TITLE = "GraphRAG for Scientific Literature"

_CSS = """
<style>
  [data-testid="stDeployButton"],
  #MainMenu,
  footer {
      display: none !important;
  }
  [data-testid="stHeader"] {
      background: transparent !important;
  }
  .block-container {
      padding-top: 1.1rem;
      padding-bottom: 3rem;
      max-width: 1360px;
  }
  [data-testid="stSidebar"] {
      background: #0D1322;
      border-right: 1px solid rgba(148, 163, 184, 0.14);
  }
  [data-testid="stSidebar"] * {
      color: #E2E8F0;
  }
  [data-testid="stSidebar"] .stCaption,
  [data-testid="stSidebar"] small {
      color: #94A3B8 !important;
  }
  .sg-hero {
      background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.14), transparent 48%),
                  linear-gradient(135deg, #0F172A 0%, #131F38 58%, #0E2439 100%);
      border: 1px solid rgba(56, 189, 248, 0.22);
      border-radius: 16px;
      padding: 1.35rem 1.65rem;
      margin-bottom: 1.15rem;
      box-shadow: 0 10px 30px rgba(2, 6, 23, 0.35);
  }
  .sg-hero-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.6rem;
      margin-bottom: 0.55rem;
  }
  .sg-badge {
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #38BDF8;
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.32);
      padding: 0.24rem 0.68rem;
      border-radius: 999px;
  }
  .sg-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
  }
  .sg-pill {
      font-size: 0.75rem;
      color: #CBD5E1;
      background: rgba(15, 23, 42, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.22);
      padding: 0.2rem 0.62rem;
      border-radius: 999px;
  }
  .sg-hero-title {
      margin: 0.1rem 0 0.35rem 0;
      font-size: 1.9rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: #F8FAFC !important;
      line-height: 1.2;
  }
  .sg-hero-sub {
      margin: 0;
      font-size: 0.96rem;
      color: #CBD5E1;
      line-height: 1.5;
  }
  .sg-section-kicker {
      margin: 0 0 0.4rem 0;
      font-size: 0.76rem;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #94A3B8;
  }
  .sg-feature-card {
      background: linear-gradient(180deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.92));
      border: 1px solid rgba(148, 163, 184, 0.16);
      border-radius: 14px;
      padding: 1.1rem 1.25rem;
      height: 100%;
  }
  .sg-feature-icon {
      display: inline-block;
      font-size: 1.1rem;
      margin-bottom: 0.45rem;
  }
  .sg-feature-card h4 {
      margin: 0 0 0.35rem 0;
      color: #F8FAFC !important;
      font-size: 0.98rem;
      font-weight: 600;
  }
  .sg-feature-card p {
      margin: 0;
      color: #94A3B8;
      font-size: 0.87rem;
      line-height: 1.5;
  }
  .sg-chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      margin-top: 0.45rem;
  }
  .sg-chip {
      font-size: 0.74rem;
      color: #BAE6FD;
      background: rgba(14, 116, 144, 0.18);
      border: 1px solid rgba(56, 189, 248, 0.24);
      padding: 0.14rem 0.52rem;
      border-radius: 999px;
  }
  .sg-chip-muted {
      color: #94A3B8;
      background: rgba(30, 41, 59, 0.65);
      border-color: rgba(148, 163, 184, 0.2);
  }
  .sg-results-summary {
      background: rgba(17, 24, 39, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.15);
      border-radius: 12px;
      padding: 0.65rem 1rem;
      font-size: 0.88rem;
      color: #CBD5E1;
  }
  .sg-results-summary strong {
      color: #F8FAFC;
  }
  [data-testid="stForm"] {
      background: rgba(17, 24, 39, 0.72);
      border-color: rgba(148, 163, 184, 0.18) !important;
      border-radius: 14px !important;
      padding: 0.95rem 1.05rem !important;
  }
  .stButton > button {
      border-radius: 10px !important;
      font-weight: 500 !important;
      transition: border-color 0.15s ease, background-color 0.15s ease;
  }
  .stButton > button:hover {
      border-color: rgba(56, 189, 248, 0.55) !important;
  }
  [data-testid="stMetric"] {
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid rgba(148, 163, 184, 0.16);
      border-radius: 12px;
      padding: 0.7rem 0.9rem;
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


def _graph_service() -> GraphService | None:
    """Return the read-only graph service, or ``None`` when unavailable."""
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
            "Summary synthesis was turned off for this search. Matching PubMed passages "
            "are shown on the right."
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
            "The literature search service is temporarily unavailable. "
            "Please try again in a moment."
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
    _ = settings
    cols = st.columns(3, gap="medium")
    cols[0].markdown(
        """
        <div class="sg-feature-card">
            <span class="sg-feature-icon">🔍</span>
            <h4>Direct PubMed Evidence</h4>
            <p>
                Retrieves relevant abstracts by semantic similarity and links directly to each
                source study.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        """
        <div class="sg-feature-card">
            <span class="sg-feature-icon">✅</span>
            <h4>Claim-Level Verification</h4>
            <p>
                Every generated finding is verified sentence by sentence against the retrieved
                abstracts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        """
        <div class="sg-feature-card">
            <span class="sg-feature-icon">🕸️</span>
            <h4>Literature Knowledge Graph</h4>
            <p>Visualize how retrieved studies, passages, and biomedical concepts connect.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    if st.checkbox(
        "Browse the knowledge graph without a search query",
        key="show_graph_explorer",
        help="Search articles, entities, or passages directly in the knowledge graph.",
    ):
        render_graph_explorer(_graph_service())


def _render_decomposition_notice(
    decomposition: QueryDecompositionResult | None,
    retrieval: RetrievalOutcome,
) -> None:
    _ = retrieval
    if decomposition is None or not decomposition.used:
        return
    with st.expander(
        f"Searched across {len(decomposition.subquestions)} focused subquestions",
        expanded=False,
    ):
        for subquestion in decomposition.subquestions:
            st.markdown(f"- {subquestion}")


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
        history_slot = st.empty()
        with st.expander("About", expanded=False):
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

    top_bar = st.columns([6.0, 1.0], vertical_alignment="center")
    top_bar[0].markdown(
        f'<div class="sg-results-summary">Showing <strong>{len(retrieval.chunks)}</strong> '
        f'matching passage(s) across <strong>{retrieval.article_count}</strong> PubMed '
        f'article(s) · <span>{retrieval.elapsed_seconds:.2f}s</span></div>',
        unsafe_allow_html=True,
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
