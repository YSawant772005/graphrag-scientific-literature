"""Unit tests for claim-level scientific generation and evidence verification."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import SecretStr

from sci_graphrag.config.settings import Settings
from sci_graphrag.generation import (
    AnswerClaim,
    AnswerGenerator,
    GenerationResponseError,
    verify_claims,
)


class Evidence:
    def __init__(self, chunk_id: str, article_id: str, text: str) -> None:
        self.chunk_id = chunk_id
        self.article_id = article_id
        self.text = text


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _openai_settings() -> Settings:
    settings = Settings(_env_file=None)
    settings.llm.provider = "openai"
    settings.llm.api_key = SecretStr("test-key")
    return settings


def test_claim_verifier_catches_contradiction_like_bc_physicians_case() -> None:
    evidence = [
        Evidence(
            chunk_id="15000338:semantic:0000",
            article_id="pmid:15000338",
            text=(
                "A survey of family physicians in British Columbia found that few "
                "respondents estimated the costs of medical care accurately, demonstrating "
                "little awareness of healthcare costs."
            ),
        )
    ]
    claims = [
        AnswerClaim(
            claim_text="Family physicians in British Columbia do know the costs of medical care.",
            supporting_chunk_ids=("15000338:semantic:0000",),
        )
    ]

    summary = verify_claims(claims, evidence)

    assert summary.supported_count == 0
    assert summary.contradicted_count == 1
    assert summary.overall_status == "CONFLICTING"
    assert summary.claims[0].verification_status == "CONTRADICTED"
    assert summary.claims[0].contradicting_chunk_ids == ("15000338:semantic:0000",)
    assert "do know" not in summary.verified_answer.lower()
    assert "contradicted" in summary.verified_answer.lower()


def test_claim_verifier_detects_directional_and_cross_chunk_contradictions() -> None:
    evidence = [
        Evidence(
            "100:semantic:0",
            "pmid:100",
            "Statin therapy increased LDL clearance and improved lipid profiles.",
        ),
        Evidence(
            "200:semantic:0",
            "pmid:200",
            "Statin therapy reduced LDL cholesterol and decreased cardiovascular events.",
        ),
        Evidence(
            "300:semantic:0",
            "pmid:300",
            "In this cohort, statin therapy did not reduce cardiovascular events.",
        ),
    ]
    # Directional opposite on cited chunk
    wrong_direction = AnswerClaim(
        claim_text="Statin therapy increased cardiovascular events.",
        supporting_chunk_ids=("200:semantic:0",),
    )
    # Cross-chunk contradiction on non-cited chunk 300
    cross_conflict = AnswerClaim(
        claim_text="Statin therapy reduced cardiovascular events.",
        supporting_chunk_ids=("200:semantic:0",),
    )

    summary = verify_claims([wrong_direction, cross_conflict], evidence)

    assert summary.claims[0].verification_status == "CONTRADICTED"
    assert summary.claims[1].verification_status == "CONTRADICTED"
    assert "300:semantic:0" in summary.claims[1].contradicting_chunk_ids


def test_claim_verifier_flags_fabricated_numbers_and_causal_overreach() -> None:
    evidence = [
        Evidence(
            "10:semantic:0",
            "pmid:10",
            "Vitamin D deficiency was associated with higher cardiovascular risk in adults.",
        )
    ]
    fabricated_number = AnswerClaim(
        claim_text="Vitamin D deficiency increased cardiovascular risk by 42%.",
        supporting_chunk_ids=("10:semantic:0",),
    )
    causal_overreach = AnswerClaim(
        claim_text="Vitamin D deficiency causes cardiovascular risk in adults.",
        supporting_chunk_ids=("10:semantic:0",),
    )
    supported_claim = AnswerClaim(
        claim_text="Vitamin D deficiency was associated with higher cardiovascular risk in adults.",
        supporting_chunk_ids=("10:semantic:0",),
    )

    summary = verify_claims([fabricated_number, causal_overreach, supported_claim], evidence)

    assert summary.claims[0].verification_status == "NOT_ESTABLISHED"
    assert "quantitative" in summary.claims[0].explanation.lower()
    assert summary.claims[1].verification_status == "NOT_ESTABLISHED"
    assert "causation" in summary.claims[1].explanation.lower()
    assert summary.claims[2].verification_status == "SUPPORTED"
    assert summary.overall_status == "PARTIALLY_SUPPORTED"
    assert "42%" not in summary.verified_answer
    assert "causes" not in summary.verified_answer


def test_llm_verifier_cannot_override_deterministic_contradiction_or_unsupported() -> None:
    evidence = [
        Evidence(
            "10:semantic:0",
            "pmid:10",
            "Vitamin D deficiency was associated with higher cardiovascular risk.",
        )
    ]
    claims = [
        AnswerClaim(
            claim_text="Vitamin D deficiency causes cardiovascular risk.",
            supporting_chunk_ids=("10:semantic:0",),
        )
    ]

    class NaiveLLMVerifier:
        def generate_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
            return {
                "verification_status": "SUPPORTED",
                "contradicting_chunk_ids": [],
                "explanation": "Looks fine to naive LLM.",
            }

    summary = verify_claims(claims, evidence, verifier_llm=NaiveLLMVerifier())
    assert summary.claims[0].verification_status == "NOT_ESTABLISHED"


def test_llm_verifier_can_downgrade_lexically_overlapping_unsupported_claim() -> None:
    evidence = [
        Evidence(
            "10:semantic:0",
            "pmid:10",
            "Vitamin D supplementation was tested in older adults for bone health.",
        )
    ]
    claims = [
        AnswerClaim(
            claim_text="Vitamin D supplementation prevented bone fractures in older adults.",
            supporting_chunk_ids=("10:semantic:0",),
        )
    ]

    class StrictLLMVerifier:
        def generate_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
            return {
                "verification_status": "NOT_ESTABLISHED",
                "contradicting_chunk_ids": [],
                "explanation": (
                    "The passage only states supplementation was tested, not that "
                    "it prevented fractures."
                ),
            }

    summary = verify_claims(claims, evidence, verifier_llm=StrictLLMVerifier())
    assert summary.claims[0].verification_status == "NOT_ESTABLISHED"
    assert "tested" in summary.claims[0].explanation


def test_verified_answer_generator_parses_claim_schema_and_filters_bad_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = [
        Evidence(
            "1:semantic:0000",
            "pmid:1",
            "Statin therapy reduced cardiovascular mortality in older adults.",
        ),
        Evidence(
            "2:semantic:0000",
            "pmid:2",
            "Few participants reported serious muscle adverse events.",
        ),
    ]
    model_payload = {
        "claims": [
            {
                "claim_text": "Statin therapy reduced cardiovascular mortality in older adults.",
                "supporting_chunk_ids": ["1:semantic:0000"],
            },
            {
                "claim_text": "Many participants reported serious muscle adverse events.",
                "supporting_chunk_ids": ["2:semantic:0000"],
            },
        ],
        "sufficient_evidence": True,
        "uncertainty_note": "",
    }
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *_args, **_kwargs: FakeResponse(
            {"choices": [{"message": {"content": json.dumps(model_payload)}}]}
        ),
    )

    generator = AnswerGenerator(_openai_settings(), verify_evidence=True)
    result = generator.generate("What are the effects of statins?", evidence)

    assert result.verification_summary is not None
    assert len(result.claims) == 2
    assert result.claims[0].verification_status == "SUPPORTED"
    assert result.claims[1].verification_status == "CONTRADICTED"
    assert result.sufficient_evidence is True
    assert "reduced cardiovascular mortality" in result.answer
    assert "Many participants" not in result.answer
    assert [c.chunk_id for c in result.citations] == ["1:semantic:0000"]


def test_claim_schema_rejects_unknown_chunk_and_extra_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = [Evidence("1:semantic:0000", "pmid:1", "Statin therapy reduced mortality.")]
    bad_payload = {
        "claims": [
            {
                "claim_text": "Statin therapy reduced mortality.",
                "supporting_chunk_ids": ["999:semantic:0000"],
            }
        ],
        "sufficient_evidence": True,
        "uncertainty_note": "",
    }
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *_args, **_kwargs: FakeResponse(
            {"choices": [{"message": {"content": json.dumps(bad_payload)}}]}
        ),
    )
    with pytest.raises(GenerationResponseError, match="not supplied as evidence"):
        AnswerGenerator(_openai_settings(), verify_evidence=True).generate("Question?", evidence)


def test_unrelated_negation_in_separate_sentence_does_not_falsely_contradict() -> None:
    evidence = [
        Evidence(
            "50:semantic:0",
            "pmid:50",
            (
                "Vitamin D deficiency was associated with higher cardiovascular risk in adults. "
                "No adverse events occurred during follow-up."
            ),
        )
    ]
    claims = [
        AnswerClaim(
            claim_text=(
                "Vitamin D deficiency was associated with higher cardiovascular risk in adults."
            ),
            supporting_chunk_ids=("50:semantic:0",),
        )
    ]

    summary = verify_claims(claims, evidence)
    assert summary.claims[0].verification_status == "SUPPORTED"
