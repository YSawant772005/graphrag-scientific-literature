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

_QUICK_TOPICS: tuple[tuple[str, str], ...] = (
    ("Statins & mortality", EXAMPLE_QUESTIONS[0]),
    ("Exercise & diabetes", EXAMPLE_QUESTIONS[1]),
    ("CBT for insomnia", EXAMPLE_QUESTIONS[2]),
    ("Vitamin D & infection", EXAMPLE_QUESTIONS[3]),
    ("Sleep & hypertension", EXAMPLE_QUESTIONS[4]),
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


def _select_example_question(question: str) -> None:
    """Populate the question input before widget instantiation on rerun."""
    st.session_state["question_text"] = question
    st.session_state["question_revision"] = int(st.session_state.get("question_revision") or 0) + 1


def render_retrieval_configuration() -> RetrievalOptions:
    """Render compact sidebar retrieval controls with semantic search as default."""
    st.subheader("Search settings")
    mode = st.radio(
        "Search strategy",
        options=list(MODE_LABELS),
        format_func=lambda key: MODE_LABELS[key],
        key="retrieval_mode",
        help="Semantic search delivers the most accurate study matching.",
    )
    top_k = st.slider(
        "Passages to inspect",
        min_value=MIN_TOP_K,
        max_value=MAX_TOP_K,
        key="top_k",
    )
    if mode == "graph":
        st.caption(
            "Graph-expanded mode adds related concept links and is best used alongside "
            "semantic comparison."
        )
    return RetrievalOptions(mode=mode, top_k=top_k)


def render_query_form() -> QuerySubmission | None:
    """Render an approachable search workspace with one-click sample topics."""
    st.markdown('<p class="sg-section-kicker">Try a sample topic</p>', unsafe_allow_html=True)
    topic_cols = st.columns(len(_QUICK_TOPICS), gap="small")
    for idx, (label, question) in enumerate(_QUICK_TOPICS):
        topic_cols[idx].button(
            label,
            key=f"quick-topic-{idx}",
            width="stretch",
            help=question,
            on_click=_select_example_question,
            args=(question,),
        )

    query_default = str(st.session_state.get("question_text", ""))
    revision = int(st.session_state.get("question_revision") or 0)
    with st.form("question_form", border=True):
        query = st.text_area(
            "Scientific question",
            value=query_default,
            key=f"question_input_{revision}",
            height=96,
            label_visibility="collapsed",
            placeholder=(
                "Ask a biomedical question — e.g. Does regular exercise improve glycaemic "
                "control in adults with type 2 diabetes?"
            ),
        )
        bar_cols = st.columns([3.1, 1.25, 1.05], vertical_alignment="center")
        generate_answer = bar_cols[0].checkbox(
            "Include verified AI summary",
            value=True,
            help="Uncheck to browse only matching PubMed passages and the topic graph.",
        )
        with bar_cols[1].popover("More options", width="stretch"):
            example = st.selectbox(
                "Choose a sample question",
                options=("(choose an example)", *EXAMPLE_QUESTIONS),
                index=0,
                help="Used automatically if the question box is blank.",
            )
            compare_strategies = st.checkbox(
                "Compare search strategies",
                value=False,
                key="compare_strategies",
                help="View semantic and graph-expanded results side by side.",
            )
            decompose_query = st.checkbox(
                "Split multi-part questions",
                value=False,
                key="decompose_query",
                help="Break complex questions into focused subquestions before searching.",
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
        st.warning("Enter a biomedical question or pick one of the sample topics above.")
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
