"""Application configuration loaded from environment variables and local .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Runtime settings for Talent Market Scout.

    Credentials are stored in memory only and masked in string representations
    so they are never accidentally logged or printed.
    """

    adzuna_app_id: str | None
    adzuna_app_key: str | None
    google_api_key: str | None
    gemini_model: str = "gemini-3.5-flash-lite"
    adzuna_default_country: str = "gb"
    target_currency: str = "GBP"
    min_relevant_postings: int = 15
    http_timeout_seconds: float = 15.0
    http_max_retries: int = 2

    def has_adzuna_credentials(self) -> bool:
        """Return True if both Adzuna App ID and App Key are non-empty and not placeholders."""
        return _is_real_secret(self.adzuna_app_id) and _is_real_secret(self.adzuna_app_key)

    def has_google_credentials(self) -> bool:
        """Return True if Google API key is non-empty and not a placeholder."""
        return _is_real_secret(self.google_api_key)

    def __repr__(self) -> str:
        return (
            "Settings("
            f"adzuna_configured={self.has_adzuna_credentials()}, "
            f"google_configured={self.has_google_credentials()}, "
            f"gemini_model={self.gemini_model!r}, "
            f"adzuna_default_country={self.adzuna_default_country!r}, "
            f"target_currency={self.target_currency!r}, "
            f"min_relevant_postings={self.min_relevant_postings}"
            ")"
        )


def _is_real_secret(value: str | None) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    placeholders = {"your_adzuna_app_id", "your_adzuna_app_key", "your_google_api_key"}
    return cleaned.lower() not in placeholders


def load_settings(env_path: str | Path | None = None) -> Settings:
    """Load settings from `.env` (if present) and environment variables."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    min_postings_raw = os.getenv("MIN_RELEVANT_POSTINGS", "15").strip()
    try:
        min_postings = max(1, int(min_postings_raw))
    except ValueError:
        min_postings = 15

    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        adzuna_default_country=os.getenv("ADZUNA_DEFAULT_COUNTRY", "gb").strip().lower() or "gb",
        target_currency=os.getenv("TARGET_CURRENCY", "GBP").strip().upper() or "GBP",
        min_relevant_postings=min_postings,
    )
