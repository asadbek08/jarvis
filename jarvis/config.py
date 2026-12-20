"""Central configuration for Jarvis OS Assistant."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_data_dir() -> Path:
    home = Path.home()
    return home / ".jarvis-os"


_PROJECT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class JarvisSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_PROJECT_ENV_FILE), str(default_data_dir() / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    openrouter_site_url: str = Field(
        default="http://localhost:8765",
        alias="OPENROUTER_SITE_URL",
    )
    openrouter_app_name: str = Field(default="Jarvis OS", alias="OPENROUTER_APP_NAME")

    # Optional Ultra-Fast Free Fast-Lane Providers (Groq / Cerebras — 300-1500 tok/s free tier)
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    cerebras_api_key: str = Field(default="", alias="CEREBRAS_API_KEY")

    # Optional Local Offline AI (Ollama auto-detection)
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_enabled: bool = Field(default=True, alias="JARVIS_OLLAMA_ENABLED")

    # Execution
    execution_mode: Literal["autopilot", "smart", "strict"] = Field(
        default="autopilot",
        alias="JARVIS_EXECUTION_MODE",
    )
    speed_mode: Literal["instant", "balanced"] = Field(
        default="instant",
        alias="JARVIS_SPEED_MODE",
    )
    # Budget routing:
    # - free_only: strictly $0 models only
    # - free_first: try $0 models first, auto-fallback to ultra-cheap Turbo models on 429
    # - turbo: lowest-latency ultra-cheap models ($0.03-$0.10/M) first with latency sorting
    budget_mode: Literal["free_only", "free_first", "turbo"] = Field(
        default="free_only",
        alias="JARVIS_BUDGET_MODE",
    )
    daily_budget_usd: float = Field(default=0.50, alias="JARVIS_DAILY_BUDGET_USD")
    max_steps: int = Field(default=25, alias="JARVIS_MAX_STEPS")
    shell_timeout: int = Field(default=60, alias="JARVIS_SHELL_TIMEOUT")

    # Server & UI (headless=True by default so Jarvis checks portals invisibly in the background)
    host: str = Field(default="127.0.0.1", alias="JARVIS_HOST")
    port: int = Field(default=8765, alias="JARVIS_PORT")
    browser_headless: bool = Field(default=True, alias="JARVIS_BROWSER_HEADLESS")

    # Model pool routing
    preferred_models: str = Field(default="", alias="JARVIS_PREFERRED_MODELS")
    excluded_models: str = Field(default="", alias="JARVIS_EXCLUDED_MODELS")
    model_cache_ttl: int = Field(default=1800, alias="JARVIS_MODEL_CACHE_TTL")

    # Data directories
    data_dir: Path = Field(default_factory=default_data_dir, alias="JARVIS_DATA_DIR")

    # Email
    email_address: str = Field(default="", alias="EMAIL_ADDRESS")
    email_password: str = Field(default="", alias="EMAIL_PASSWORD")
    email_imap_host: str = Field(default="imap.gmail.com", alias="EMAIL_IMAP_HOST")
    email_imap_port: int = Field(default=993, alias="EMAIL_IMAP_PORT")
    email_smtp_host: str = Field(default="smtp.gmail.com", alias="EMAIL_SMTP_HOST")
    email_smtp_port: int = Field(default=587, alias="EMAIL_SMTP_PORT")

    # Telegram
    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str = Field(default="", alias="TELEGRAM_CHAT_ID")
    telegram_api_id: str = Field(default="", alias="TELEGRAM_API_ID")
    telegram_api_hash: str = Field(default="", alias="TELEGRAM_API_HASH")
    telegram_phone: str = Field(default="", alias="TELEGRAM_PHONE")

    # Voice (en-GB-RyanNeural = refined British male JARVIS-style neural voice)
    tts_voice: str = Field(default="en-GB-RyanNeural", alias="JARVIS_TTS_VOICE")
    # Local STT backend: parakeet (English-only NVIDIA Parakeet TDT v2 via onnx-asr) | whisper (faster-whisper)
    stt_backend: Literal["parakeet", "whisper"] = Field(
        default="parakeet",
        alias="JARVIS_STT_BACKEND",
    )
    parakeet_model: str = Field(
        default="nemo-parakeet-tdt-0.6b-v2",
        alias="JARVIS_PARAKEET_MODEL",
    )
    whisper_model: str = Field(default="small", alias="JARVIS_WHISPER_MODEL")
    whisper_language: str = Field(default="en", alias="JARVIS_WHISPER_LANGUAGE")
    wake_word: str = Field(default="jarvis", alias="JARVIS_WAKE_WORD")

    @property
    def os_name(self) -> str:
        sys_name = platform.system().lower()
        if "windows" in sys_name:
            return "windows"
        if "darwin" in sys_name:
            return "macos"
        return "linux"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"

    @property
    def browser_profile_dir(self) -> Path:
        return self.data_dir / "browser_profile"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def plugins_dir(self) -> Path:
        return self.data_dir / "plugins"

    @property
    def model_cache_path(self) -> Path:
        return self.data_dir / "openrouter_free_models.json"

    @property
    def preferred_model_list(self) -> list[str]:
        return [m.strip() for m in self.preferred_models.split(",") if m.strip()]

    @property
    def excluded_model_list(self) -> list[str]:
        return [m.strip() for m in self.excluded_models.split(",") if m.strip()]

    @property
    def has_openrouter_key(self) -> bool:
        k = (self.openrouter_api_key or "").strip()
        return bool(k and k != "sk-or-v1-your-key-here")

    @property
    def has_fast_lane_key(self) -> bool:
        return bool((self.groq_api_key or "").strip() or (self.cerebras_api_key or "").strip())

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.browser_profile_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> JarvisSettings:
    settings = JarvisSettings()
    settings.ensure_dirs()
    return settings
