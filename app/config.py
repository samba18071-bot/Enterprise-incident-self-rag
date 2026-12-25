"""Centralized application settings loaded from environment variables / `.env`.

Supports plug-and-play providers:
  - LLM: Groq (`openai/gpt-oss-120b`) OR OpenAI (`gpt-5-mini`).
  - Vector Store: Pinecone (`text-embedding-3-large`) OR built-in Local SQLite Hybrid (BM25 + TF-IDF).
  - Web Search: Tavily (`langchain-tavily`) when `TAVILY_API_KEY` is configured.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration matching `.env.example`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider selection (defaults to Groq)
    llm_provider: Literal["auto", "groq", "openai"] = "groq"

    # Groq (Open-weight high-speed LPU inference)
    groq_api_key: str = ""
    groq_chat_model: str = "openai/gpt-oss-120b"

    # OpenAI (Generation + Embeddings — matches original diagram)
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-5-mini"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_embedding_dimensions: int = 3072

    # Vector Store provider selection (defaults to free built-in Local Hybrid RRF)
    vector_store_provider: Literal["auto", "pinecone", "local"] = "local"
    enable_local_embeddings: bool = True
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Optional production security & horizontal scaling (blank = local single-node defaults)
    app_api_key: str = ""
    rate_limit_chat_per_min: int = 20
    rate_limit_upload_per_min: int = 15
    redis_url: str = ""
    checkpoint_backend: Literal["auto", "sqlite", "postgres"] = "auto"
    postgres_url: str = ""

    # Pinecone (Private Runbook Vector DB)
    pinecone_api_key: str = ""
    pinecone_index_name: str = "enterprise-incident-runbooks"
    pinecone_namespace: str = "runbooks"

    # Tavily (Web Search Fallback)
    tavily_api_key: str = ""

    # Local storage
    sqlite_db_path: Path = Path("./data/incident_copilot.db")
    upload_dir: Path = Path("./data/uploads")

    # Document chunking (matches the architecture diagram)
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval & safety limits so Self-RAG loops always terminate
    retrieval_top_k: int = 3
    max_retrieval_retries: int = 2
    max_web_retries: int = 1
    max_answer_revisions: int = 2

    def service_readiness(self) -> dict[str, bool]:
        """Report which external integrations have keys configured (never exposes secrets)."""
        return {
            "groq": bool(self.groq_api_key.strip()),
            "openai": bool(self.openai_api_key.strip()),
            "pinecone": bool(self.pinecone_api_key.strip()),
            "tavily": bool(self.tavily_api_key.strip()),
            "api_auth": bool(self.app_api_key.strip()),
            "local_embeddings": self.enable_local_embeddings,
        }

    def active_llm_provider(self) -> Literal["openai", "groq", "none"]:
        if self.llm_provider == "openai":
            return "openai" if self.openai_api_key.strip() else "none"
        if self.llm_provider == "groq":
            return "groq" if self.groq_api_key.strip() else "none"
        # auto: prefer Groq first, then OpenAI if configured
        if self.groq_api_key.strip():
            return "groq"
        if self.openai_api_key.strip():
            return "openai"
        return "none"

    def active_llm_model(self) -> str | None:
        provider = self.active_llm_provider()
        if provider == "openai":
            return self.openai_chat_model
        if provider == "groq":
            return self.groq_chat_model
        return None

    def active_vector_store(self) -> Literal["pinecone", "local"]:
        has_cloud = bool(self.openai_api_key.strip() and self.pinecone_api_key.strip())
        if self.vector_store_provider == "pinecone" and has_cloud:
            return "pinecone"
        if self.vector_store_provider == "auto" and has_cloud:
            return "pinecone"
        return "local"

    def active_web_search(self) -> Literal["tavily", "disabled"]:
        return "tavily" if self.tavily_api_key.strip() else "disabled"

    def active_checkpointer(self) -> Literal["sqlite", "postgres"]:
        if self.checkpoint_backend == "postgres":
            return "postgres"
        if self.checkpoint_backend == "auto" and self.postgres_url.strip():
            return "postgres"
        return "sqlite"

    def active_rate_limiter(self) -> Literal["memory", "redis"]:
        return "redis" if self.redis_url.strip() else "memory"

    @classmethod
    def without_env_file(cls, **overrides: Any) -> "Settings":
        """Create Settings ignoring `.env` (useful for defaults and isolated tests)."""
        return cls(_env_file=None, **overrides)  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
