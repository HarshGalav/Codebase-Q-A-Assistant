"""Runtime settings, overridable with CODEQA_* environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODEQA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    max_file_bytes: int = 1_000_000
    ollama_url: str = "http://localhost:11434"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


def get_settings() -> Settings:
    return Settings()
