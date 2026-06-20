"""Application configuration, loaded from environment variables."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Postgres (pgvector) — async driver
    database_url: str = "postgresql+asyncpg://ragas:ragas@postgres:5432/ragas"

    # Redis — used for the Arq job queue and pub/sub progress channel
    redis_url: str = "redis://redis:6379"

    # Anthropic
    anthropic_api_key: str = ""
    judge_model: str = ""  # set via JUDGE_MODEL — the model id for the LLM judges
    generator_model: str = ""  # set via GENERATOR_MODEL — the model id for answer generation

    # Embeddings: "local" (sentence-transformers) or "hash" (zero-dependency fallback)
    embedding_provider: str = "local"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # RAG defaults
    chunk_size: int = 800
    chunk_overlap: int = 120
    default_top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
