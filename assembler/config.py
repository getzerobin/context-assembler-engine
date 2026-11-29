"""Frozen runtime settings for the assembler, read from environment variables with defaults."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global settings. Each field can be overridden by an env var of the same name."""

    model_config = SettingsConfigDict(frozen=True, extra="ignore")

    MODEL_NAME: str = "gpt-4o-mini"
    CONTEXT_WINDOW: int = Field(default=128_000, gt=0)
    DEFAULT_OUTPUT_RESERVE: int = Field(default=512, ge=0)
    SEED: int = 42
    CACHE_DIR: Path = Path(".cache")

    @model_validator(mode="after")
    def _reserve_fits_window(self) -> "Settings":
        if self.DEFAULT_OUTPUT_RESERVE >= self.CONTEXT_WINDOW:
            raise ValueError("DEFAULT_OUTPUT_RESERVE must be smaller than CONTEXT_WINDOW")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, built once from the environment."""
    return Settings()
