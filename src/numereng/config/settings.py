"""Configuration boundaries for numereng."""

from pydantic import BaseModel, Field

from numereng.config.workspace import configured_store_root


class Settings(BaseModel):
    """Package-level runtime settings."""

    environment: str = Field(default="dev")
    store_root: str = Field(default_factory=configured_store_root)


def load_settings() -> Settings:
    """Load bootstrap settings."""
    return Settings()
