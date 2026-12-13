"""Shared test fixtures for Talent Market Scout."""

from __future__ import annotations

import pytest

from talent_market_scout.config import Settings


@pytest.fixture
def configured_settings() -> Settings:
    """Return test settings with dummy non-empty credentials."""
    return Settings(
        adzuna_app_id="test_app_id",
        adzuna_app_key="test_app_key",
        google_api_key="test_google_key",
        gemini_model="gemini-2.5-flash",
        adzuna_default_country="gb",
        target_currency="GBP",
        min_relevant_postings=15,
        http_timeout_seconds=5.0,
        http_max_retries=2,
    )
