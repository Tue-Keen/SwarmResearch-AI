"""Central configuration. Every tunable is read here, from the environment or a .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ACADEMIC_PROVIDERS = ("europe_pmc", "openalex", "crossref", "semantic_scholar")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True)

    # --- LLM (any OpenAI-compatible endpoint) ---
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = ""
    openai_base_url: str = ""
    llm_response_format: Literal["none", "json_object", "json_schema"] = "json_object"
    llm_timeout_seconds: float = Field(180, gt=0)
    llm_retry_attempts: int = Field(3, ge=0, le=10)
    llm_max_output_tokens: int = Field(8000, ge=256)
    llm_context_tokens: int = Field(128_000, ge=4096)
    llm_temperature: float | None = None
    # Sent only when set: many models and servers reject it.
    llm_reasoning_effort: Literal["", "none", "minimal", "low", "medium", "high"] = ""

    # --- Search ---
    search_provider: Literal["none", "tavily", "brave", "serper", "searxng"] = "tavily"
    search_api_key: SecretStr = SecretStr("")
    searxng_url: str = ""
    academic_providers: str = ",".join(ACADEMIC_PROVIDERS)
    openalex_api_key: SecretStr = SecretStr("")
    semantic_scholar_api_key: SecretStr = SecretStr("")
    contact_email: str = ""

    # --- Storage ---
    database_url: str = "sqlite:///research.db"

    # --- Research limits ---
    max_research_sources: int = Field(20, ge=1, le=100)
    max_research_depth: Literal["quick", "standard", "deep"] = "deep"
    max_revision_loops: int = Field(2, ge=0, le=5)
    max_agent_loops: int = Field(1, ge=1, le=5)
    max_claims: int = Field(25, ge=1, le=100)
    quality_threshold: int = Field(85, ge=0, le=100)
    source_excerpt_chars: int = Field(3500, ge=500, le=20_000)
    max_concurrent_runs: int = Field(2, ge=1, le=10)
    max_queued_runs: int = Field(20, ge=0, le=1000)

    # --- Spending limits, per research run (0 disables a limit) ---
    max_llm_calls_per_run: int = Field(60, ge=1)
    max_tokens_per_run: int = Field(1_000_000, ge=0)
    max_cost_usd_per_run: float = Field(0, ge=0)
    llm_input_price_per_1m: float = Field(0, ge=0)
    llm_output_price_per_1m: float = Field(0, ge=0)
    max_run_seconds: int = Field(3600, ge=0)

    # --- HTTP ---
    http_timeout_seconds: float = Field(20, gt=0)
    http_retry_attempts: int = Field(3, ge=0, le=8)
    http_max_bytes: int = Field(3_000_000, ge=10_000)
    pdf_max_bytes: int = Field(20_000_000, ge=10_000)
    pdf_max_pages: int = Field(60, ge=1, le=500)
    respect_robots_txt: bool = True

    # --- API and logging ---
    api_auth_token: SecretStr = SecretStr("")
    # Names the API may be reached by. "*" allows any.
    api_allowed_hosts: str = "localhost,127.0.0.1,[::1]"
    # Web pages on these addresses may call the API from a browser. None by default.
    api_cors_origins: str = ""
    # Per client address; 0 turns a limit off.
    api_requests_per_minute: int = Field(300, ge=0)
    api_costly_requests_per_minute: int = Field(20, ge=0)
    api_max_body_bytes: int = Field(65_536, ge=1024)
    dashboard_password: SecretStr = SecretStr("")
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    @field_validator("log_level")
    @classmethod
    def _level(cls, value: str) -> str:
        value = value.upper()
        if value not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        return value

    @field_validator("academic_providers")
    @classmethod
    def _academic(cls, value: str) -> str:
        names = [n.strip().lower() for n in value.split(",") if n.strip()]
        unknown = [n for n in names if n not in (*ACADEMIC_PROVIDERS, "none")]
        if unknown:
            raise ValueError(f"Unknown ACADEMIC_PROVIDERS: {', '.join(unknown)}")
        return ",".join(n for n in names if n != "none")

    @property
    def academic_provider_list(self) -> list[str]:
        return [n for n in self.academic_providers.split(",") if n]

    @property
    def litellm_model(self) -> str:
        """The model string LiteLLM (used inside Swarms) needs.

        A custom base URL is an OpenAI-compatible server, which LiteLLM selects by the
        ``openai/`` prefix. It is added even to a name that starts with ``openai/``, because LiteLLM
        strips one prefix and the server needs its own name back. Without a base URL, the name is
        passed through untouched.
        """
        if self.openai_base_url:
            return f"openai/{self.openai_model}"
        return self.openai_model

    @property
    def search_key_is_example(self) -> bool:
        """The example text from the instructions was copied in place of a real key."""
        return "your-key" in self.search_api_key.get_secret_value().lower().replace(" ", "-")

    @property
    def search_key(self) -> str:
        return "" if self.search_key_is_example else self.search_api_key.get_secret_value().strip()

    @property
    def search_without_key(self) -> bool:
        """Tavily allows light use with no key or account."""
        return self.search_provider == "tavily" and not self.search_key

    @property
    def web_search_ready(self) -> bool:
        if self.search_provider == "none":
            return False
        if self.search_provider == "searxng":
            return bool(self.searxng_url)
        return self.search_without_key or bool(self.search_key)

    def problems(self) -> list[str]:
        """Configuration errors that stop research from starting."""
        found = []
        if not self.openai_model:
            found.append("OPENAI_MODEL is not set.")
        if not self.openai_api_key.get_secret_value() and not self.openai_base_url:
            found.append("OPENAI_API_KEY is not set (or set OPENAI_BASE_URL for a local server).")
        if not self.web_search_ready and not self.academic_provider_list:
            found.append("No search source is configured (web or academic).")
        if self.max_cost_usd_per_run and not (self.llm_input_price_per_1m or self.llm_output_price_per_1m):
            found.append("MAX_COST_USD_PER_RUN needs LLM_INPUT_PRICE_PER_1M and LLM_OUTPUT_PRICE_PER_1M.")
        return found

    def notices(self) -> list[str]:
        """Limitations worth showing that do not stop research."""
        found = []
        if self.search_without_key:
            found.append("Web search uses Tavily's free access without a key, which allows only light use.")
        elif not self.web_search_ready:
            found.append("Web search is not configured; only academic databases will be searched.")
        if "openalex" in self.academic_provider_list and not self.openalex_api_key.get_secret_value():
            found.append("OPENALEX_API_KEY is not set; OpenAlex allows very little use without it.")
        return found

    def secret_values(self) -> list[str]:
        secrets = (
            self.openai_api_key,
            self.search_api_key,
            self.openalex_api_key,
            self.semantic_scholar_api_key,
            self.api_auth_token,
            self.dashboard_password,
        )
        return [s.get_secret_value() for s in secrets if len(s.get_secret_value()) >= 6]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
