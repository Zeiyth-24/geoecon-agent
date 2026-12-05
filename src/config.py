from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Application configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    groq_api_key: str = ""
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "geoecon_knowledge"
    ollama_base_url: str = "http://localhost:11434"
    ollama_lora_model: str = "geoecon-wto-lora"

    primary_gemini_model: str = "gemini-3.5-flash-lite"
    fallback_gemini_model: str = "gemini-3.1-flash-lite"
    primary_groq_model: str = "openai/gpt-oss-120b"
    fallback_groq_model: str = "openai/gpt-oss-20b"

    project_root: Path = Field(default=PROJECT_ROOT)
    duckdb_path: Path = Field(default=PROJECT_ROOT / "data" / "processed" / "geoecon.duckdb")
    memory_db_path: Path = Field(default=PROJECT_ROOT / "data" / "processed" / "agent_memory.sqlite")
    llm_cache_path: Path = Field(default=PROJECT_ROOT / "data" / "processed" / "llm_cache.sqlite")


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings singleton."""
    return AppSettings()
