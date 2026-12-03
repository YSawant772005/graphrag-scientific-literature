"""NCBI PubMed E-utilities client and PubMed XML parsing."""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sci_graphrag.ingestion.models import FetchReport, PubMedRecord, SourceTrack
from sci_graphrag.io import ensure_dir

LOGGER = logging.getLogger(__name__)

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_ESEARCH_RESULTS = 9999
MONTHS = {
    "jan": "01",
    "feb": "02",
    "mar": "03",
    "apr": "04",
    "may": "05",
    "jun": "06",
    "jul": "07",
    "aug": "08",
    "sep": "09",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}


class NCBIRequestError(RuntimeError):
    """Raised when an NCBI request cannot be completed after retries."""


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _normalize_month(value: str) -> str:
    stripped = value.strip()
    if stripped.isdigit():
        return stripped.zfill(2)
    return MONTHS.get(stripped[:3].lower(), stripped)


def _format_date_element(element: ET.Element | None) -> str:
    if element is None:
        return ""
    medline_date = _element_text(element.find("MedlineDate"))
    if medline_date:
        return medline_date
    year = _element_text(element.find("Year"))
    month = _normalize_month(_element_text(element.find("Month")))
    day = _element_text(element.find("Day")).zfill(2) if _element_text(element.find("Day")) else ""
    if not year:
        return ""
    parts = [year]
    if month:
        parts.append(month)
    if day:
        parts.append(day)
    return "-".join(parts)


def _extract_publication_date(article: ET.Element) -> str:
    article_date = _format_date_element(article.find("./MedlineCitation/Article/ArticleDate"))
    if article_date:
        return article_date
    journal_date = _format_date_element(
        article.find("./MedlineCitation/Article/Journal/JournalIssue/PubDate")
    )
    if journal_date:
        return journal_date
    return _format_date_element(article.find("./MedlineCitation/DateCompleted"))


def _extract_abstract_sections(article: ET.Element) -> tuple[dict[str, str], ...]:
    sections: list[dict[str, str]] = []
    for element in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
        text = _element_text(element)
        if not text:
            continue
        label = (element.attrib.get("Label") or "").strip()
        sections.append({"label": label, "text": text})
    return tuple(sections)


def _join_abstract(sections: Sequence[dict[str, str]]) -> str:
    parts = []
    for section in sections:
        label = section.get("label", "").strip()
        text = section.get("text", "").strip()
        if not text:
            continue
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts)


def _extract_publication_types(article: ET.Element) -> tuple[str, ...]:
    values = []
    for element in article.findall("./MedlineCitation/Article/PublicationTypeList/PublicationType"):
        text = _element_text(element)
        if text:
            values.append(text)
    return tuple(values)


def _is_retraction_related(article: ET.Element, publication_types: Sequence[str]) -> bool:
    if any("retract" in value.lower() for value in publication_types):
        return True
    for element in article.findall("./MedlineCitation/CommentsCorrectionsList/CommentsCorrections"):
        ref_type = (element.attrib.get("RefType") or "").lower()
        if "retract" in ref_type:
            return True
    return False


def parse_pubmed_xml(
    xml_text: str,
    source_track: SourceTrack,
    retrieved_at: str | None = None,
) -> tuple[PubMedRecord, ...]:
    """Parse a PubMed EFetch XML payload into normalized records."""
    root = ET.fromstring(xml_text)
    timestamp = retrieved_at or utc_now_iso()
    records: list[PubMedRecord] = []
    for article in root.findall(".//PubmedArticle"):
        pmid_element = article.find("./MedlineCitation/PMID")
        pmid_text = _element_text(pmid_element)
        if not pmid_text:
            LOGGER.warning("Skipping PubMed article without a PMID")
            continue
        try:
            pmid = int(pmid_text)
        except ValueError:
            LOGGER.warning("Skipping PubMed article with non-numeric PMID %r", pmid_text)
            continue
        sections = _extract_abstract_sections(article)
        abstract = _join_abstract(sections)
        publication_types = _extract_publication_types(article)
        records.append(
            PubMedRecord(
                pmid=pmid,
                title=_element_text(
                    article.find("./MedlineCitation/Article/ArticleTitle")
                ),
                abstract=abstract,
                abstract_sections=sections,
                publication_date=_extract_publication_date(article),
                publication_types=publication_types,
                retraction_flag=_is_retraction_related(article, publication_types),
                has_abstract=bool(abstract.strip()),
                source_track=source_track,
                retrieved_at=timestamp,
            )
        )
    return tuple(records)


class NCBIClient:
    """Rate-limited, retrying client for the NCBI E-utilities endpoints."""

    def __init__(
        self,
        *,
        tool: str,
        email: str,
        api_key: str | None = None,
        rate_limit: float = 3.0,
        timeout_seconds: float = 90.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if not tool.strip():
            raise ValueError("NCBI tool name must not be empty")
        if not email.strip():
            raise ValueError("NCBI email must not be empty")
        self.tool = tool.strip()
        self.email = email.strip()
        self._api_key = api_key.strip() if api_key else None
        self.api_key_used = bool(self._api_key)
        allowed_rate = 10.0 if self._api_key else 3.0
        self.rate_limit = min(max(rate_limit, 0.1), allowed_rate)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._min_interval = 1.0 / self.rate_limit
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._opener = opener
        self._last_request_at = 0.0

    def _throttle(self) -> None:
        elapsed = self._clock() - self._last_request_at
        wait_for = self._min_interval - elapsed
        if wait_for > 0:
            self._sleep(wait_for)
        self._last_request_at = self._clock()

    def _common_params(self) -> dict[str, str]:
        params = {
            "db": "pubmed",
            "tool": self.tool,
            "email": self.email,
        }
        if self._api_key:
            params["api_key"] = self._api_key
        return params

    def _request(self, endpoint: str, params: dict[str, str]) -> str:
        payload = dict(self._common_params())
        payload.update(params)
        url = f"{EUTILS_BASE_URL}/{endpoint}?{urllib.parse.urlencode(payload)}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            request = urllib.request.Request(
                url,
                headers={"User-Agent": f"{self.tool}/1.0"},
            )
            try:
                with self._opener(request, timeout=self.timeout_seconds) as response:
                    return response.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                last_error = exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if exc.code not in RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                    raise NCBIRequestError(
                        f"NCBI {endpoint} failed with HTTP {exc.code}"
                    ) from exc
                delay = float(retry_after) if retry_after else 1.0 * (2**attempt)
                LOGGER.warning(
                    "NCBI %s HTTP %s; retrying in %.1fs (attempt %d/%d)",
                    endpoint,
                    exc.code,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                self._sleep(delay)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise NCBIRequestError(f"NCBI {endpoint} network failure") from exc
                delay = 1.0 * (2**attempt)
                LOGGER.warning(
                    "NCBI %s network error; retrying in %.1fs (attempt %d/%d)",
                    endpoint,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                self._sleep(delay)
        raise NCBIRequestError(f"NCBI {endpoint} failed: {last_error}")

    def esearch(
        self,
        term: str,
        *,
        retmax: int = 0,
        retstart: int = 0,
        sort: str = "pub_date",
    ) -> dict[str, Any]:
        """Run an ESearch query and return the ``esearchresult`` object."""
        text = self._request(
            "esearch.fcgi",
            {
                "term": term,
                "retmode": "json",
                "retmax": str(retmax),
                "retstart": str(retstart),
                "sort": sort,
            },
        )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise NCBIRequestError("NCBI ESearch returned non-JSON content") from exc
        result = payload.get("esearchresult")
        if not isinstance(result, dict):
            raise NCBIRequestError("NCBI ESearch response did not contain esearchresult")
        return result

    def _collect_pmid_range(
        self,
        term: str,
        start: int,
        end: int,
        *,
        pmids: list[int],
        seen: set[int],
        sort: str,
        depth: int = 0,
    ) -> None:
        range_term = f"({term}) AND {start}:{end}[uid]"
        result = self.esearch(range_term, retmax=MAX_ESEARCH_RESULTS, sort=sort)
        try:
            count = int(result.get("count", 0))
        except (TypeError, ValueError) as exc:
            raise NCBIRequestError("NCBI ESearch returned an invalid range count") from exc
        if count == 0:
            return
        result_ids = [int(value) for value in result.get("idlist") or []]
        if count <= MAX_ESEARCH_RESULTS:
            if len(result_ids) != count:
                raise NCBIRequestError(
                    "NCBI ESearch range returned an incomplete set: "
                    f"{len(result_ids)} IDs for {count} records in {start}:{end}[uid]"
                )
            for pmid in result_ids:
                if pmid not in seen:
                    seen.add(pmid)
                    pmids.append(pmid)
            return
        if start >= end:
            raise NCBIRequestError(
                f"NCBI ESearch range {start}:{end}[uid] exceeds the 9,999-result "
                "limit and cannot be split further"
            )
        LOGGER.info(
            "Splitting PMID range %d:%d (count=%d, depth=%d)",
            start,
            end,
            count,
            depth,
        )
        sub_width = max(1, math.ceil((end - start + 1) / 10))
        sub_start = start
        while sub_start <= end:
            sub_end = min(end, sub_start + sub_width - 1)
            self._collect_pmid_range(
                term,
                sub_start,
                sub_end,
                pmids=pmids,
                seen=seen,
                sort=sort,
                depth=depth + 1,
            )
            sub_start = sub_end + 1

    def esearch_all(
        self,
        term: str,
        *,
        range_width: int = 250000,
        max_pmid: int = 50000000,
        sort: str = "pub_date",
    ) -> tuple[int, list[int]]:
        """Retrieve every PMID for a query.

        NCBI ESearch returns at most the first 9,999 PubMed records for a query,
        even when ``retstart`` is used. For larger result sets this method
        partitions the search by non-overlapping PMID ranges, recursively
        splitting any range that still exceeds the limit, and verifies that the
        collected union matches the reported total.
        """
        first = self.esearch(term, retmax=0, sort=sort)
        try:
            total_count = int(first.get("count", 0))
        except (TypeError, ValueError) as exc:
            raise NCBIRequestError("NCBI ESearch returned an invalid count") from exc
        if total_count == 0:
            return 0, []
        if total_count <= MAX_ESEARCH_RESULTS:
            result = self.esearch(term, retmax=total_count, sort=sort)
            pmids = [int(value) for value in result.get("idlist") or []]
            if len(pmids) != total_count:
                raise NCBIRequestError(
                    "NCBI ESearch returned an incomplete result set: "
                    f"{len(pmids)} IDs for {total_count} records"
                )
            return total_count, pmids

        effective_width = max(1, min(range_width, 10_000_000))
        pmids: list[int] = []
        seen: set[int] = set()
        ranges = 0
        for start in range(0, max_pmid + 1, effective_width):
            end = min(max_pmid, start + effective_width - 1)
            self._collect_pmid_range(
                term,
                start,
                end,
                pmids=pmids,
                seen=seen,
                sort=sort,
            )
            ranges += 1
            if ranges % 25 == 0:
                LOGGER.info(
                    "ESearch PMID ranges processed=%d collected=%d/%d",
                    ranges,
                    len(pmids),
                    total_count,
                )
        if len(pmids) != total_count:
            raise NCBIRequestError(
                "NCBI ESearch complete-pool verification failed: "
                f"collected {len(pmids)} unique PMIDs but the query reports {total_count}. "
                "The PMID range bound may be too low or NCBI may have changed the result set."
            )
        LOGGER.info("ESearch complete pool verified: %d unique PMIDs", len(pmids))
        return total_count, pmids

    def efetch(self, pmids: Iterable[int], *, rettype: str = "abstract") -> str:
        """Fetch PubMed XML for a batch of PMIDs."""
        ids = [str(int(value)) for value in pmids]
        if not ids:
            return "<PubmedArticleSet />"
        return self._request(
            "efetch.fcgi",
            {
                "id": ",".join(ids),
                "retmode": "xml",
                "rettype": rettype,
            },
        )

    def fetch_records(
        self,
        pmids: Sequence[int],
        *,
        source_track: SourceTrack,
        batch_size: int = 100,
        raw_dir: Path | None = None,
    ) -> FetchReport:
        """Fetch and parse records in batches, recording missing and failed IDs."""
        requested = tuple(dict.fromkeys(int(value) for value in pmids))
        records: list[PubMedRecord] = []
        seen: set[int] = set()
        duplicates: set[int] = set()
        missing: set[int] = set()
        failed_batches: list[int] = []
        raw_paths: list[str] = []
        request_count = 0
        if raw_dir is not None:
            ensure_dir(raw_dir)

        for batch_index, start in enumerate(range(0, len(requested), batch_size)):
            batch = requested[start : start + batch_size]
            request_count += 1
            try:
                xml_text = self.efetch(batch)
            except NCBIRequestError:
                LOGGER.exception(
                    "EFetch failed for %s batch starting at index %d", source_track, start
                )
                failed_batches.append(batch_index)
                missing.update(batch)
                continue

            if raw_dir is not None:
                raw_path = raw_dir / f"{source_track}_batch_{batch_index:03d}.xml"
                raw_path.write_text(xml_text, encoding="utf-8", newline="\n")
                raw_paths.append(str(raw_path))

            parsed = parse_pubmed_xml(xml_text, source_track)
            parsed_pmids = {record.pmid for record in parsed}
            for record in parsed:
                if record.pmid in seen:
                    duplicates.add(record.pmid)
                    continue
                seen.add(record.pmid)
                records.append(record)
            missing.update(set(batch) - parsed_pmids)
            LOGGER.info(
                "EFetch %s batch=%d requested=%d parsed=%d missing=%d",
                source_track,
                batch_index,
                len(batch),
                len(parsed),
                len(set(batch) - parsed_pmids),
            )

        return FetchReport(
            records=tuple(records),
            requested_pmids=requested,
            missing_pmids=tuple(sorted(missing)),
            duplicate_pmids=tuple(sorted(duplicates)),
            failed_batches=tuple(failed_batches),
            request_count=request_count,
            raw_xml_paths=tuple(raw_paths),
        )
