"""Question entry and retrieval-configuration controls."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from app.services.retrieval_service import MODE_LABELS, RetrievalMode, RetrievalOptions
from app.utils.config import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from app.utils.state import clear_results

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "What is the association between statin use and cardiovascular mortality in older adults?",
    "Does exercise training improve glycaemic control in adults with type 2 diabetes?",
    "What evidence supports the use of cognitive behavioural therapy for chronic insomnia?",
    "Are vitamin D levels associated with respiratory infection risk?",
    "How does sleep duration relate to hypertension in middle-aged adults?",
)


@dataclass(frozen=True)
class QuerySubmission:
    """A validated question and whether answer generation was requested."""

    query: str
    generate_answer: bool


def render_retrieval_configuration() -> RetrievalOptions:
    """Render the sidebar strategy controls with vector-only as the default."""
    st.subheader("Retrieval configuration")
    mode = st.radio(
        "Retrieval strategy",
        options=list(MODE_LABELS),
        format_func=lambda key: MODE_LABELS[key],
        index=0,
        help=(
            "Vector-only is the default because Phase 4.2 found that the current graph "
            "reranker reduces ranking quality on the evaluation sample."
        ),
    )
    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=MIN_TOP_K,
        max_value=MAX_TOP_K,
        value=DEFAULT_TOP_K,
        help="The retrieval pipeline returns this many ranked chunks.",
    )
    if mode == "graph":
        st.warning(
            "Experimental graph-expanded ranking. The current production graph reranker "
            "may reduce retrieval quality compared with vector-only retrieval.",
            icon="⚠️",
        )
    else:
        st.caption(
            "Recommended. Vector-only retrieval was the strongest strategy in the Phase 4.2 "
            "holdout evaluation."
        )
    return RetrievalOptions(mode=RetrievalMode(mode), top_k=top_k)


def render_query_form() -> QuerySubmission | None:
    """Render the main question form and return a submission when valid."""
    st.subheader("Ask a scientific question")
    query_default = str(st.session_state.get("question_text", ""))
    with st.form("question_form"):
        query = st.text_area(
            "Scientific question",
            value=query_default,
            height=120,
            placeholder=(
                "e.g. What is the association between statin use and cardiovascular "
                "mortality in older adults?"
            ),
        )
        example = st.selectbox(
            "Example questions",
            options=("(choose an example)", *EXAMPLE_QUESTIONS),
            index=0,
            help="Selecting an example fills the question field when it is empty.",
        )
        generate_answer = st.checkbox(
            "Generate an evidence-grounded answer when a provider is available",
            value=True,
            help=(
                "If the configured provider is unavailable, retrieval still runs and the "
                "evidence remains inspectable. No mock answer is shown."
            ),
        )
        submitted = st.form_submit_button("Search literature", type="primary")
    if not submitted:
        return None

    active_query = query.strip()
    if not active_query and example != "(choose an example)":
        active_query = example
    if not active_query:
        st.session_state["question_text"] = ""
        clear_results(st.session_state)
        st.warning("Enter a scientific question or choose an example.")
        return None

    st.session_state["question_text"] = active_query
    return QuerySubmission(query=active_query, generate_answer=generate_answer)


__all__ = [
    "EXAMPLE_QUESTIONS",
    "QuerySubmission",
    "render_query_form",
    "render_retrieval_configuration",
]
