"""Settings, read from environment variables or a `.env` file in the working directory."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Folder for the database and personal files. Git-ignored by default.
    resumefit_home: Path = Path("data")
    # Your base resume (the one every tailored version starts from). Default: <home>/resume.pdf
    resume_pdf: Path | None = None
    log_level: str = "WARNING"

    llm_provider: Literal["ollama", "openai"] = "ollama"
    chat_model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text"
    embed_dimensions: int = 768
    # nomic-embed-text expects these task prefixes; leave empty for models that don't.
    embed_document_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "
    llm_timeout_seconds: float = 120.0
    llm_context_tokens: int = 8192
    # Cap on generated tokens, so a model stuck repeating itself fails fast instead of hanging.
    llm_max_output_tokens: int = 1024

    # Local models served by Ollama (https://ollama.com).
    ollama_url: str = "http://localhost:11434"

    # Any OpenAI-compatible API.
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str | None = None

    @property
    def db_path(self) -> Path:
        return self.resumefit_home / "resumefit.db"

    @property
    def base_resume(self) -> Path:
        return self.resume_pdf or self.resumefit_home / "resume.pdf"

    @property
    def library_dir(self) -> Path:
        return self.resumefit_home / "library"


@lru_cache
def get_settings() -> Settings:
    return Settings()
