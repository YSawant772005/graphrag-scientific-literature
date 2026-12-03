"""Unit tests for PubMed EFetch XML normalization."""

from __future__ import annotations

from sci_graphrag.ingestion.pubmed import parse_pubmed_xml

SAMPLE_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>21645374</PMID>
      <Article>
        <ArticleTitle>Do <i>mitochondria</i> matter?</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Programmed cell death is regulated.</AbstractText>
          <AbstractText Label="METHODS">Leaves were imaged.</AbstractText>
        </Abstract>
        <Journal>
          <JournalIssue>
            <PubDate><Year>2011</Year><Month>Jun</Month><Day>6</Day></PubDate>
          </JournalIssue>
        </Journal>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
          <PublicationType>Retracted Publication</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>2</PMID>
      <Article>
        <ArticleTitle>Record without an abstract</ArticleTitle>
        <Journal>
          <JournalIssue>
            <PubDate><MedlineDate>1999 Jan-Feb</MedlineDate></PubDate>
          </JournalIssue>
        </Journal>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_pubmed_xml_extracts_required_fields() -> None:
    records = parse_pubmed_xml(
        SAMPLE_XML,
        "supplemental_query",
        retrieved_at="2026-12-03T00:00:00+00:00",
    )

    assert len(records) == 2
    first = records[0]
    assert first.pmid == 21645374
    assert first.title == "Do mitochondria matter?"
    assert first.abstract == (
        "BACKGROUND: Programmed cell death is regulated. METHODS: Leaves were imaged."
    )
    assert first.abstract_sections == (
        {"label": "BACKGROUND", "text": "Programmed cell death is regulated."},
        {"label": "METHODS", "text": "Leaves were imaged."},
    )
    assert first.publication_date == "2011-06-06"
    assert first.retraction_flag is True
    assert first.has_abstract is True
    assert first.source_track == "supplemental_query"
    assert first.retrieved_at == "2026-12-03T00:00:00+00:00"


def test_parse_pubmed_xml_flags_missing_abstract_and_medline_date() -> None:
    records = parse_pubmed_xml(SAMPLE_XML, "pubmedqa_linked")
    second = records[1]

    assert second.pmid == 2
    assert second.abstract == ""
    assert second.has_abstract is False
    assert second.publication_date == "1999 Jan-Feb"
    assert second.retraction_flag is False
    assert second.source_track == "pubmedqa_linked"


def test_parse_pubmed_xml_ignores_non_article_payloads() -> None:
    records = parse_pubmed_xml("<PubmedArticleSet />", "pubmedqa_linked")
    assert records == ()
