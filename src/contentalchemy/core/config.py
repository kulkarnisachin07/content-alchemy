"""Application settings, read from environment variables and `.env`.

Every API key is optional here: the app should start with whatever keys are
present, and each provider checks for its own key when it is first used.
Keys are `SecretStr`, so they never show up in logs, reprs or tracebacks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Settings field -> human-readable provider name (used by the key check).
API_KEY_FIELDS: dict[str, str] = {
    "openai_api_key": "OpenAI (LLM + images)",
    "anthropic_api_key": "Anthropic Claude (LLM fallback)",
    "google_api_key": "Google Gemini / Imagen (fallback)",
    "serpapi_api_key": "SerpAPI (search)",
    "tavily_api_key": "Tavily (search)",
    "perplexity_api_key": "Perplexity (search fallback)",
    "stability_api_key": "Stability AI (image fallback)",
    "cloudflare_api_token": "Cloudflare Workers AI (free image fallback; also needs CLOUDFLARE_ACCOUNT_ID)",
    "langsmith_api_key": "LangSmith (tracing)",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"

    # Provider API keys — field names map to upper-case env vars, e.g. OPENAI_API_KEY.
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    serpapi_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    perplexity_api_key: SecretStr | None = None
    stability_api_key: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_account_id: str | None = None  # not a secret: it identifies the account in the API URL
    langsmith_api_key: SecretStr | None = None

    # Model choices
    openai_model: str = "gpt-5-mini"

    # Images: Cloudflare (free) first, OpenAI as the fallback
    openai_image_model: str = "gpt-image-2"
    openai_image_quality: Literal["low", "medium", "high"] = "low"
    image_dir: str = "data/images"

    # Quality gate: pass mark (weighted judge score, 1-10) and revisions allowed per artifact
    quality_threshold: float = 7.0
    quality_max_revisions: int = 2

    # Research agent preset: "lite" (1 LLM call, small prompt; for demos) or "full"
    research_mode: Literal["lite", "full"] = "lite"

    # Search + page cache (SQLite). 0 hours turns it off.
    search_cache_db: str = "data/search_cache.sqlite"
    search_cache_hours: float = 24

    # Brand profiles (YAML with a top-level `profiles:` list) and the one used when none is chosen
    brands_file: str = "evals/datasets/brand_profiles.yaml"
    default_brand: str | None = None  # e.g. "brewly"; empty = neutral voice

    # Web app: show LLM/image costs (sidebar meter, per-turn caption). Costs are always logged.
    show_costs: bool = False

    # Where chat sessions are saved (LangGraph SQLite checkpointer), relative to the project root
    sessions_db: str = "data/sessions.sqlite"

    def configured_keys(self) -> dict[str, bool]:
        """Map each API-key field to whether it has a non-empty value."""
        result = {}
        for field in API_KEY_FIELDS:
            value: SecretStr | None = getattr(self, field)
            result[field] = bool(value and value.get_secret_value().strip())
        return result


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them."""
    return Settings()
