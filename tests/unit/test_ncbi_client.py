"""Unit tests for the NCBI client, paging, parsing, and retry behavior."""

from __future__ import annotations

import json
import urllib.error
from email.message import Message

import pytest

from sci_graphrag.ingestion.pubmed import NCBIClient, NCBIRequestError


class FakeResponse:
    def __init__(self, body: str) -> None:
        self.body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body.encode("utf-8")


class SequenceOpener:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.urls: list[str] = []
        self.user_agents: list[str | None] = []

    def __call__(self, request: object, timeout: float = 0) -> FakeResponse:
        self.urls.append(request.full_url)  # type: ignore[attr-defined]
        self.user_agents.append(request.get_header("User-agent"))  # type: ignore[attr-defined]
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(str(response))


def _client(opener: SequenceOpener, **kwargs: object) -> NCBIClient:
    return NCBIClient(
        tool="test_tool",
        email="test@example.org",
        opener=opener,  # type: ignore[arg-type]
        sleep_fn=lambda seconds: None,
        **kwargs,
    )


def test_esearch_all_complete_small_pool_and_sends_identification() -> None:
    opener = SequenceOpener(
        [
            json.dumps({"esearchresult": {"count": "3", "idlist": []}}),
            json.dumps({"esearchresult": {"count": "3", "idlist": ["1", "2", "3"]}}),
        ]
    )
    client = _client(opener)

    count, pmids = client.esearch_all("test query")

    assert count == 3
    assert pmids == [1, 2, 3]
    assert len(opener.urls) == 2
    assert "tool=test_tool" in opener.urls[0]
    assert "email=test%40example.org" in opener.urls[0]
    assert "api_key" not in opener.urls[0]
    assert opener.user_agents[0] == "test_tool/1.0"


def test_esearch_all_recursively_splits_pool_over_result_limit() -> None:
    responses = [
        json.dumps({"esearchresult": {"count": "10000", "idlist": []}}),
        json.dumps({"esearchresult": {"count": "10000", "idlist": []}}),
    ]
    for start in range(0, 10000, 1000):
        responses.append(
            json.dumps(
                {
                    "esearchresult": {
                        "count": "1000",
                        "idlist": [str(pmid) for pmid in range(start, start + 1000)],
                    }
                }
            )
        )
    opener = SequenceOpener(responses)
    client = _client(opener)

    count, pmids = client.esearch_all(
        "test query",
        range_width=10000,
        max_pmid=9999,
    )

    assert count == 10000
    assert pmids == list(range(10000))
    assert len(set(pmids)) == 10000
    assert len(opener.urls) == 12


def test_fetch_records_reports_missing_pmids() -> None:
    xml = """<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID>1</PMID><Article>
          <ArticleTitle>Only one</ArticleTitle>
          <Abstract><AbstractText>Abstract text.</AbstractText></Abstract>
        </Article></MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""
    opener = SequenceOpener([xml])
    client = _client(opener)

    report = client.fetch_records([1, 2], source_track="supplemental_query")

    assert [record.pmid for record in report.records] == [1]
    assert report.missing_pmids == (2,)
    assert report.request_count == 1


def test_retryable_http_error_is_retried_then_succeeds() -> None:
    error = urllib.error.HTTPError(
        "https://example.org",
        503,
        "Service Unavailable",
        Message(),
        None,
    )
    opener = SequenceOpener(
        [error, json.dumps({"esearchresult": {"count": "0", "idlist": []}})]
    )
    client = _client(opener, max_retries=1)

    result = client.esearch("test query")

    assert result["count"] == "0"
    assert len(opener.urls) == 2


def test_non_retryable_http_error_raises() -> None:
    error = urllib.error.HTTPError(
        "https://example.org",
        400,
        "Bad Request",
        Message(),
        None,
    )
    opener = SequenceOpener([error])
    client = _client(opener)

    with pytest.raises(NCBIRequestError, match="HTTP 400"):
        client.esearch("bad query")


def test_rate_limit_throttles_requests() -> None:
    sleeps: list[float] = []
    client = NCBIClient(
        tool="test_tool",
        email="test@example.org",
        rate_limit=2.0,
        sleep_fn=sleeps.append,
        clock_fn=lambda: 0.0,
    )

    client._throttle()

    assert sleeps == pytest.approx([0.5])
