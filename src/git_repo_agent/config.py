"""Typed configuration, loaded from the environment / .env via pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- models ---
    anthropic_api_key: str
    main_model: str = "claude-sonnet-4-6"       # the agent's reasoning model
    summary_model: str = "claude-haiku-4-5"     # cheap model for summarization (F12)

    # --- observability (optional) ---
    langsmith_api_key: str | None = None
    langsmith_tracing: bool = False
    langsmith_project: str = "git-repo-agent"

    # --- storage / paths (fleshed out per feature) ---
    vector_store_dir: str = ".vector_store"          # F1
    # checkpoint_db: str = ".checkpoints.sqlite"  # F13


settings = Settings()  # import this singleton elsewhere
