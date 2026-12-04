"""Question entry and retrieval-configuration controls."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from app.services.retrieval_service import MODE_LABELS, RetrievalOptions
from app.utils.config import MAX_TOP_K, MIN_TOP_K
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
    compare_strategies: bool = False
    decompose_query: bool = False


def build_query_submission(
    query: str,
    example: str,
    *,
    generate_answer: bool,
    compare_strategies: bool,
    decompose_query: bool = False,
) -> QuerySubmission | None:
    """Normalize the form fields and choose an example only when input is blank."""
    active_query = query.strip()
    if not active_query and example != "(choose an example)":
        active_query = example.strip()
    if not active_query:
        return None
    return QuerySubmission(
        query=active_query,
        generate_answer=generate_answer,
        compare_strategies=compare_strategies,
        decompose_query=decompose_query,
    )


def render_retrieval_configuration() -> RetrievalOptions:
    """Render compact sidebar retrieval controls with vector-only as default."""
    st.subheader("Retrieval")
    mode = st.radio(
        "Strategy",
        options=list(MODE_LABELS),
        format_func=lambda key: MODE_LABELS[key],
        key="retrieval_mode",
        help="Vector-only is the recommended default (Phase 4.2 MRR 0.965).",
    )
    top_k = st.slider(
        "Passages (top-k)",
        min_value=MIN_TOP_K,
        max_value=MAX_TOP_K,
        key="top_k",
    )
    if mode == "graph":
        st.warning("Experimental mode: may displace stronger vector results.", icon="⚠️")
    return RetrievalOptions(mode=mode, top_k=top_k)


def render_query_form() -> QuerySubmission | None:
    """Render a clean search bar with advanced options tucked into a popover."""
    query_default = str(st.session_state.get("question_text", ""))
    with st.form("question_form", border=True):
        query = st.text_area(
            "Scientific question",
            value=query_default,
            height=82,
            label_visibility="collapsed",
            placeholder=(
                "Ask a scientific question (e.g. Does exercise improve glycaemic control "
                "in type 2 diabetes?)"
            ),
        )
        bar_cols = st.columns([1.4, 1.2, 1.0])
        generate_answer = bar_cols[0].checkbox(
            "Generate verified answer",
            value=True,
            help="Uncheck to search literature and graph only.",
        )
        with bar_cols[1].popover("Options & examples", width="stretch"):
            example = st.selectbox(
                "Load an example question",
                options=("(choose an example)", *EXAMPLE_QUESTIONS),
                index=0,
                help="Used automatically if the question box is empty.",
            )
            compare_strategies = st.checkbox(
                "Compare vector vs graph",
                value=False,
                key="compare_strategies",
            )
            decompose_query = st.checkbox(
                "Decompose complex query",
                value=False,
                key="decompose_query",
            )
        submitted = bar_cols[2].form_submit_button(
            "Search",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return None

    submission = build_query_submission(
        query,
        example,
        generate_answer=generate_answer,
        compare_strategies=compare_strategies,
        decompose_query=decompose_query,
    )
    if submission is None:
        st.session_state["question_text"] = ""
        clear_results(st.session_state)
        st.warning("Enter a scientific question or pick an example under Options.")
        return None

    st.session_state["question_text"] = submission.query
    return submission


__all__ = [
    "EXAMPLE_QUESTIONS",
    "QuerySubmission",
    "build_query_submission",
    "render_query_form",
    "render_retrieval_configuration",
]
