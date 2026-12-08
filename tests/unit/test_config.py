"""Unit tests for typed configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from sci_graphrag.config import Settings, get_settings, reload_settings


def test_default_settings_load() -> None:
    settings = get_settings()

    assert isinstance(settings, Settings)
    assert settings.dataset.pubmedqa_dataset_id == "qiaojin/PubMedQA"
    assert settings.dataset.pubmedqa_subset == "pqa_labeled"
    assert settings.dataset.pubmedqa_split == "train"
    assert settings.dataset.pubmedqa_eval_size == 1000
    assert settings.dataset.total_corpus_size == 5000
    assert settings.dataset.supplemental_size == 4000
    assert settings.dataset.seed == 42
    assert "clinical trial[Publication Type]" in settings.dataset.pubmed_query
    assert "humans[MeSH Terms]" in settings.dataset.pubmed_query
    assert settings.embedding.dimension == 384
    assert settings.graph.embedding_dimension == 384
    assert settings.graph.neo4j_image == "neo4j:2026.10.2"
    assert settings.graph.apoc_version == "2026.10.2"
    assert settings.graph.gds_version == "2026.10"
    assert settings.graph.entity_model == "en_core_sci_sm"
    assert settings.graph.embedding_dimension == 384
    assert settings.graph.similarity_threshold == 0.85
    assert settings.graph.similarity_top_k == 20
    assert settings.graph.similarity_concurrency == 1


def test_default_directories_are_derived_from_project_root() -> None:
    settings = get_settings()
    root = Path(settings.paths.project_root)

    assert settings.paths.data_dir == root / "data"
    assert settings.paths.raw_data_dir == root / "data" / "raw"
    assert settings.paths.processed_data_dir == root / "data" / "processed"
    assert settings.paths.chunks_dir == root / "data" / "chunks"
    assert settings.paths.embeddings_dir == root / "data" / "embeddings"
    assert settings.paths.manifests_dir == root / "data" / "manifests"
    assert settings.paths.evaluation_dir == root / "data" / "evaluation"
    assert settings.paths.reports_dir == root / "reports"
    assert settings.paths.docs_dir == root / "docs"


def test_nested_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_DATASET__TOTAL_CORPUS_SIZE", "250")
    monkeypatch.setenv("GRAPHRAG_DATASET__PUBMEDQA_EVAL_SIZE", "50")
    monkeypatch.setenv("GRAPHRAG_DATASET__SUPPLEMENTAL_SIZE", "200")
    monkeypatch.setenv("GRAPHRAG_CHUNKING__CLUSTERING_ALGORITHM", "hdbscan")
    monkeypatch.setenv("GRAPHRAG_LLM__PROVIDER", "openai")
    monkeypatch.setenv("GRAPHRAG_LLM__TEMPERATURE", "0.25")
    monkeypatch.setenv("GRAPHRAG_LLM__TGI_MODEL", "biomed-tgi")

    settings = reload_settings()

    assert settings.dataset.total_corpus_size == 250
    assert settings.dataset.pubmedqa_eval_size == 50
    assert settings.dataset.supplemental_size == 200
    assert settings.chunking.clustering_algorithm == "hdbscan"
    assert settings.llm.provider == "openai"
    assert settings.llm.temperature == 0.25
    assert settings.llm.tgi_model == "biomed-tgi"


def test_standard_secret_aliases_are_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    monkeypatch.setenv("NCBI_API_KEY", "ncbi-test-key")
    monkeypatch.setenv("NCBI_EMAIL", "researcher@example.org")
    monkeypatch.setenv("GRAPHRAG_LLM__PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("NEO4J_PASSWORD", "neo4j-test-password")

    settings = reload_settings()

    assert isinstance(settings.dataset.hf_token, SecretStr)
    assert settings.dataset.hf_token.get_secret_value() == "hf-test-token"
    assert isinstance(settings.dataset.pubmed_api_key, SecretStr)
    assert settings.dataset.pubmed_api_key.get_secret_value() == "ncbi-test-key"
    assert settings.dataset.pubmed_email == "researcher@example.org"
    assert isinstance(settings.llm.api_key, SecretStr)
    assert settings.llm.api_key.get_secret_value() == "openai-test-key"
    assert isinstance(settings.graph.password, SecretStr)
    assert settings.graph.password.get_secret_value() == "neo4j-test-password"


def test_openai_key_is_not_loaded_for_tgi_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_LLM__PROVIDER", "tgi")
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-send-to-tgi")
    monkeypatch.setenv("TGI_API_KEY", "tgi-test-key")

    settings = reload_settings()

    assert settings.llm.api_key is not None
    assert settings.llm.api_key.get_secret_value() == "tgi-test-key"


def test_generic_llm_key_is_an_explicit_provider_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LLM__PROVIDER", "tgi")
    monkeypatch.setenv("GRAPHRAG_LLM__API_KEY", "explicit-generic-key")
    monkeypatch.setenv("TGI_API_KEY", "provider-alias-key")

    settings = reload_settings()

    assert settings.llm.api_key is not None
    assert settings.llm.api_key.get_secret_value() == "explicit-generic-key"


def test_context_and_decomposition_settings_are_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LLM__CONTEXT_WINDOW_TOKENS", "4096")
    monkeypatch.setenv("GRAPHRAG_LLM__MAX_TOKENS", "512")
    monkeypatch.setenv("GRAPHRAG_LLM__MAX_SUBQUESTIONS", "6")

    settings = reload_settings()

    assert settings.llm.context_window_tokens == 4096
    assert settings.llm.max_tokens == 512
    assert settings.llm.max_subquestions == 6


def test_context_window_must_reserve_output_tokens() -> None:
    with pytest.raises(ValidationError, match="context_window_tokens"):
        Settings(
            _env_file=None,
            llm={"context_window_tokens": 1024, "max_tokens": 1024},
        )


def test_neo4j_password_alias_is_loaded_from_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    (tmp_path / ".env").write_text("NEO4J_PASSWORD=local-test-password\n", encoding="utf-8")

    settings = reload_settings()

    assert settings.graph.password.get_secret_value() == "local-test-password"


def test_secrets_are_masked_in_representations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "do-not-print-this-password")
    monkeypatch.setenv("NCBI_API_KEY", "do-not-print-this-key")

    settings = reload_settings()

    assert "do-not-print-this-password" not in repr(settings)
    assert "do-not-print-this-password" not in str(settings)
    assert "do-not-print-this-key" not in repr(settings)
    assert "do-not-print-this-key" not in str(settings)


def test_invalid_embedding_dimension_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_EMBEDDING__DIMENSION", "768")

    with pytest.raises(ValidationError, match="embedding.dimension"):
        reload_settings()


def test_mismatched_graph_dimension_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_GRAPH__EMBEDDING_DIMENSION", "512")

    with pytest.raises(ValidationError, match="graph.embedding_dimension"):
        reload_settings()


def test_phase2_graph_settings_can_be_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_GRAPH__ENTITY_MODEL", "en_core_sci_sm")
    monkeypatch.setenv("GRAPHRAG_GRAPH__SIMILARITY_TOP_K", "32")
    monkeypatch.setenv("GRAPHRAG_GRAPH__BATCH_SIZE", "250")

    settings = reload_settings()

    assert settings.graph.entity_model == "en_core_sci_sm"
    assert settings.graph.similarity_top_k == 32
    assert settings.graph.batch_size == 250


def test_invalid_chunk_overlap_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_CHUNKING__FIXED_MAX_TOKENS", "64")
    monkeypatch.setenv("GRAPHRAG_CHUNKING__FIXED_OVERLAP_TOKENS", "64")

    with pytest.raises(ValidationError, match="fixed_overlap_tokens"):
        reload_settings()


def test_inconsistent_corpus_sizes_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_DATASET__TOTAL_CORPUS_SIZE", "5000")
    monkeypatch.setenv("GRAPHRAG_DATASET__PUBMEDQA_EVAL_SIZE", "1000")
    monkeypatch.setenv("GRAPHRAG_DATASET__SUPPLEMENTAL_SIZE", "3000")

    with pytest.raises(ValidationError, match="total_corpus_size"):
        reload_settings()


def test_ollama_api_key_alias_loads_for_ollama_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAPHRAG_LLM__PROVIDER", "ollama")
    monkeypatch.setenv("GRAPHRAG_LLM__OLLAMA_BASE_URL", "https://ollama.com")
    monkeypatch.setenv("GRAPHRAG_LLM__OLLAMA_MODEL", "gemma4:31b")
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-cloud-test-key")

    settings = reload_settings()

    assert settings.llm.provider == "ollama"
    assert settings.llm.ollama_base_url == "https://ollama.com"
    assert settings.llm.ollama_model == "gemma4:31b"
    assert settings.llm.api_key is not None
    assert settings.llm.api_key.get_secret_value() == "ollama-cloud-test-key"
