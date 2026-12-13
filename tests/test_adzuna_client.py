"""Unit tests for the Adzuna Jobs API client."""

from __future__ import annotations

import httpx
import pytest

from talent_market_scout.adzuna_client import (
    AdzunaAPIError,
    AdzunaAuthError,
    AdzunaClient,
    AdzunaConfigError,
    AdzunaMalformedResponseError,
    AdzunaNetworkError,
    AdzunaRateLimitError,
)
from talent_market_scout.config import Settings


def _make_client(handler, settings: Settings) -> AdzunaClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return AdzunaClient(settings=settings, http_client=http_client, sleep_fn=lambda _: None)


def test_missing_credentials_raises_config_error() -> None:
    settings = Settings(adzuna_app_id=None, adzuna_app_key=None, google_api_key=None)
    client = AdzunaClient(settings=settings)
    with pytest.raises(AdzunaConfigError, match="ADZUNA_APP_ID"):
        client.search_jobs("Data Analyst", "London")


def test_successful_search_parses_postings(configured_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/gb/search/1" in str(request.url)
        return httpx.Response(
            200,
            json={
                "count": 142,
                "results": [
                    {
                        "id": "1001",
                        "title": "Data Analyst",
                        "company": {"display_name": "Acme Corp"},
                        "location": {"display_name": "London, UK"},
                        "description": "SQL and Python required.",
                        "created": "2026-12-01T10:00:00Z",
                        "salary_min": 45000,
                        "salary_max": 55000,
                        "salary_is_predicted": "0",
                        "contract_time": "full_time",
                        "contract_type": "permanent",
                        "redirect_url": "https://example.com/1001",
                    }
                ],
            },
        )

    client = _make_client(handler, configured_settings)
    result = client.search_jobs("Data Analyst", "London", country="gb")
    assert result.total_count == 142
    assert len(result.postings) == 1
    posting = result.postings[0]
    assert posting.id == "1001"
    assert posting.company == "Acme Corp"
    assert posting.currency == "GBP"
    assert posting.salary_is_predicted is False


def test_rate_limit_retries_bounded_and_never_leaks_secrets(configured_settings: Settings) -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, json={"error": "rate limit"})

    client = _make_client(handler, configured_settings)
    with pytest.raises(AdzunaRateLimitError) as exc_info:
        client.search_jobs("Data Analyst", "London")

    assert attempts == configured_settings.http_max_retries + 1
    assert "test_app_id" not in str(exc_info.value)
    assert "test_app_key" not in str(exc_info.value)


def test_auth_error_does_not_retry_or_leak_secrets(configured_settings: Settings) -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    client = _make_client(handler, configured_settings)
    with pytest.raises(AdzunaAuthError) as exc_info:
        client.search_jobs("Data Analyst", "London")

    assert attempts == 1
    assert "test_app_id" not in str(exc_info.value)
    assert "test_app_key" not in str(exc_info.value)


def test_timeout_retries_bounded_and_raises_network_error(configured_settings: Settings) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out", request=request)

    client = _make_client(handler, configured_settings)
    with pytest.raises(AdzunaNetworkError) as exc_info:
        client.search_jobs("Data Analyst", "London")

    assert attempts == configured_settings.http_max_retries + 1
    assert "test_app_key" not in str(exc_info.value)


def test_malformed_json_raises_readable_error(configured_settings: Settings) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    client = _make_client(handler, configured_settings)
    with pytest.raises(AdzunaMalformedResponseError, match="invalid JSON"):
        client.search_jobs("Data Analyst", "London")


def test_server_error_retries_then_raises_api_error(configured_settings: Settings) -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="Service Unavailable")

    client = _make_client(handler, configured_settings)
    with pytest.raises(AdzunaAPIError, match="503"):
        client.search_jobs("Data Analyst", "London")

    assert attempts == configured_settings.http_max_retries + 1
