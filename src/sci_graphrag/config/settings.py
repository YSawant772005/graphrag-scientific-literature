"""Typed application settings loaded from environment variables and ``.env``."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_EMBEDDING_DIMENSION = 384


def _default_project_root() -> Path:
    """Resolve the project root without relying on the process working directory."""
    configured = os.getenv("GRAPHRAG_PROJECT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    source_root = Path(__file__).resolve().parents[3]
    if (source_root / "pyproject.toml").is_file():
        return source_root

    return Path.cwd().resolve()


def _secret_from_env(name: str) -> SecretStr | None:
    value = os.getenv(name)
    if not value:
        value = dotenv_values(".env").get(name)
    return SecretStr(value) if value else None


class PathSettings(BaseModel):
    """Filesystem locations for source data, generated artifacts, and reports."""

    project_root: Path = Field(default_factory=_default_project_root)
    data_dir: Path | None = None
    raw_data_dir: Path | None = None
    processed_data_dir: Path | None = None
    chunks_dir: Path | None = None
    embeddings_dir: Path | None = None
    manifests_dir: Path | None = None
    evaluation_dir: Path | None = None
    reports_dir: Path | None = None
    docs_dir: Path | None = None
    logs_dir: Path | None = None

    @model_validator(mode="after")
    def fill_default_directories(self) -> PathSettings:
        root = self.project_root
        if self.data_dir is None:
            self.data_dir = root / "data"
        if self.raw_data_dir is None:
            self.raw_data_dir = self.data_dir / "raw"
        if self.processed_data_dir is None:
            self.processed_data_dir = self.data_dir / "processed"
        if self.chunks_dir is None:
            self.chunks_dir = self.data_dir / "chunks"
        if self.embeddings_dir is None:
            self.embeddings_dir = self.data_dir / "embeddings"
        if self.manifests_dir is None:
            self.manifests_dir = self.data_dir / "manifests"
        if self.evaluation_dir is None:
            self.evaluation_dir = self.data_dir / "evaluation"
        if self.reports_dir is None:
            self.reports_dir = root / "reports"
        if self.docs_dir is None:
            self.docs_dir = root / "docs"
        if self.logs_dir is None:
            self.logs_dir = root / "logs"
        return self


class DatasetSettings(BaseModel):
    """Approved Phase 1 data sources and deterministic corpus selection."""

    pubmedqa_dataset_id: str = "qiaojin/PubMedQA"
    pubmedqa_subset: str = "pqa_labeled"
    pubmedqa_split: str = "train"
    pubmedqa_eval_size: int = Field(default=1000, gt=0)
    total_corpus_size: int = Field(default=5000, gt=0)
    supplemental_size: int = Field(default=4000, gt=0)
    pubmed_query_id: str = "clinical_human_trials_observational_2018_2024_v1"
    pubmed_query: str = (
        "((clinical trial[Publication Type]) OR (observational study[Publication Type]) OR "
        "(randomized controlled trial[Publication Type])) AND humans[MeSH Terms] AND "
        "hasabstract[text] AND English[lang] AND "
        '("2018/01/01"[Date - Publication] : "2024/12/31"[Date - Publication])'
    )
    pubmed_pmid_range_width: int = Field(default=250000, gt=0, le=10_000_000)
    pubmed_max_pmid: int = Field(default=50_000_000, gt=0)
    pubmed_fetch_batch_size: int = Field(default=100, gt=0, le=200)
    pubmed_tool: str = "sci_graphrag_phase1"
    pubmed_email: str = ""
    pubmed_api_key: SecretStr | None = None
    pubmed_rate_limit: float = Field(default=3.0, gt=0.0, le=10.0)
    seed: int = 42
    cache_dir: Path | None = None
    hf_token: SecretStr | None = None

    @model_validator(mode="after")
    def load_standard_token_aliases(self) -> DatasetSettings:
        if self.hf_token is None:
            self.hf_token = _secret_from_env("HF_TOKEN")
        if self.pubmed_api_key is None:
            self.pubmed_api_key = _secret_from_env("NCBI_API_KEY")
        if not self.pubmed_email:
            self.pubmed_email = os.getenv("NCBI_EMAIL", "")
        return self


class EmbeddingSettings(BaseModel):
    """Sentence-embedding model configuration."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = Field(default=SUPPORTED_EMBEDDING_DIMENSION, gt=0)
    batch_size: int = Field(default=32, gt=0)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    normalize_embeddings: bool = True


class ChunkingSettings(BaseModel):
    """Parameters shared by the three chunking strategies."""

    fixed_max_tokens: int = Field(default=100, gt=0)
    fixed_overlap_tokens: int = Field(default=0, ge=0)
    sentence_max_tokens: int = Field(default=100, gt=0)
    semantic_max_tokens: int = Field(default=100, gt=0)
    clustering_algorithm: Literal["agglomerative", "hdbscan"] = "agglomerative"
    random_seed: int = 42


class GraphSettings(BaseModel):
    """Neo4j connection and Phase 2 graph-construction configuration."""

    neo4j_image: str = "neo4j:2026.10.2"
    apoc_version: str = "2026.10.2"
    gds_version: str = "2026.10"
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: SecretStr = Field(default_factory=lambda: SecretStr(""))
    database: str = "neo4j"
    vector_index_name: str = "chunk_embedding"
    embedding_dimension: int = Field(default=SUPPORTED_EMBEDDING_DIMENSION, ge=1, le=4096)
    similarity_function: Literal["cosine"] = "cosine"
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    similarity_top_k: int = Field(default=20, gt=0)
    similarity_concurrency: int = Field(default=1, gt=0)
    similarity_random_seed: int = 42
    batch_size: int = Field(default=500, gt=0)
    entity_extraction_batch_size: int = Field(default=64, gt=0)
    entity_model: str = "en_core_sci_sm"
    vector_index_wait_seconds: float = Field(default=60.0, gt=0.0)
    max_traversal_depth: int = Field(default=2, ge=1, le=2)
    max_expanded_chunks: int = Field(default=20, gt=0)
    vector_query_mode: Literal["auto", "legacy", "cypher25"] = "auto"

    @model_validator(mode="after")
    def load_standard_password_alias(self) -> GraphSettings:
        if not self.password.get_secret_value():
            password = _secret_from_env("NEO4J_PASSWORD")
            if password is not None:
                self.password = password
        return self


class LLMSettings(BaseModel):
    """Provider-independent generation configuration."""

    provider: Literal["openai", "ollama", "tgi"] = "ollama"
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"
    tgi_base_url: str = "http://localhost:8080"
    tgi_model: str = "tgi"
    api_key: SecretStr | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    context_window_tokens: int = Field(default=8192, gt=0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_subquestions: int = Field(default=4, ge=2, le=8)

    @model_validator(mode="after")
    def load_standard_api_key_alias(self) -> LLMSettings:
        if self.max_tokens >= self.context_window_tokens:
            raise ValueError("llm.max_tokens must be smaller than llm.context_window_tokens")
        if self.api_key is not None:
            return self
        if self.provider == "openai":
            self.api_key = _secret_from_env("OPENAI_API_KEY")
        elif self.provider == "ollama":
            self.api_key = _secret_from_env("OLLAMA_API_KEY")
        elif self.provider == "tgi":
            self.api_key = _secret_from_env("TGI_API_KEY")
        return self


class EvaluationSettings(BaseModel):
    """Metric configuration used in Phase 4."""

    recall_k_values: tuple[int, ...] = (5, 10)
    bert_score_model: str = "roberta-large-mnli"
    reference_field: str = "long_answer"


class AppSettings(BaseModel):
    """Application-level runtime settings."""

    name: str = "GraphRAG for Scientific Literature"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["text", "json"] = "text"


class Settings(BaseSettings):
    """Root settings object with cross-field consistency checks."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GRAPHRAG_",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    paths: PathSettings = Field(default_factory=PathSettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    graph: GraphSettings = Field(default_factory=GraphSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    app: AppSettings = Field(default_factory=AppSettings)

    @model_validator(mode="after")
    def validate_consistency(self) -> Settings:
        if self.embedding.dimension != SUPPORTED_EMBEDDING_DIMENSION:
            raise ValueError(
                f"embedding.dimension must be {SUPPORTED_EMBEDDING_DIMENSION} for all-MiniLM-L6-v2"
            )
        if self.graph.embedding_dimension != self.embedding.dimension:
            raise ValueError("graph.embedding_dimension must match embedding.dimension")
        if self.chunking.fixed_overlap_tokens >= self.chunking.fixed_max_tokens:
            raise ValueError("chunking.fixed_overlap_tokens must be smaller than fixed_max_tokens")
        if self.dataset.pubmedqa_eval_size + self.dataset.supplemental_size != (
            self.dataset.total_corpus_size
        ):
            raise ValueError(
                "dataset.pubmedqa_eval_size + dataset.supplemental_size must equal "
                "dataset.total_corpus_size"
            )
        if any(k <= 0 for k in self.evaluation.recall_k_values):
            raise ValueError("evaluation.recall_k_values must contain positive integers")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the settings cache and load a fresh instance."""
    get_settings.cache_clear()
    return get_settings()
