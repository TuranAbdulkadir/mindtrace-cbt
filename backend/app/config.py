"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the stateless MindTrace CBT API."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MindTrace CBT API"
    app_version: str = "0.1.0-phase1"
    app_env: str = "development"
    log_level: str = "INFO"
    low_memory_mode: bool = False

    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001"
    session_signing_secret: str = "dev-only-change-before-deploy-secret"
    session_token_ttl_seconds: int = 7200
    max_input_chars: int = 500
    rate_limit_max_requests: int = 15
    rate_limit_window_seconds: int = 60
    global_rate_limit_max_requests: int = 120
    global_rate_limit_window_seconds: int = 60

    presenter_pin: str = "cbt-demo-2026"
    presenter_max_failures: int = 5
    presenter_lockout_seconds: int = 60
    site_access_password: str = ""

    # Crisis hotlines (keep configurable & verify official campus contact before class)
    crisis_emergency_tr_number: str = "112"
    crisis_emergency_tr_label: str = "112 Acil Çağrı Merkezi (Turkey Emergency)"
    campus_counseling_name: str = "University Psychological Counseling Unit (Verify Official Contact)"
    campus_counseling_phone: str = "Verify-Official-Campus-Extension"

    # Primary LLM + Voice settings (OpenAI $5 prepaid or free fallbacks)
    llm_mode: str = "openai"
    tts_provider: str = "edge"
    openai_api_key: str = ""
    openai_model: str = "gpt-6.2-sol"
    openai_stt_model: str = "gpt-4o-mini-transcribe"
    openai_tts_model: str = "gpt-4o-mini-tts"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_timeout_seconds: float = 22.0

    @property
    def origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
