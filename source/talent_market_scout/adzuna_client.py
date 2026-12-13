"""Adzuna Jobs API client with timeouts, bounded HTTP retries, and safe error handling."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import httpx

from talent_market_scout.config import Settings
from talent_market_scout.models import AdzunaSearchResponse, JobPosting

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "gb": "GBP",
    "us": "USD",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "nz": "NZD",
    "sg": "SGD",
    "za": "ZAR",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "es": "EUR",
    "it": "EUR",
    "be": "EUR",
    "pl": "PLN",
    "br": "BRL",
    "mx": "MXN",
    "ch": "CHF",
}


class AdzunaError(Exception):
    """Base exception for Adzuna client errors."""


class AdzunaConfigError(AdzunaError):
    """Raised when Adzuna credentials are missing or invalid."""


class AdzunaAuthError(AdzunaError):
    """Raised when Adzuna rejects the credentials (401/403)."""


class AdzunaRateLimitError(AdzunaError):
    """Raised when Adzuna returns HTTP 429 after bounded retries."""


class AdzunaNetworkError(AdzunaError):
    """Raised on network or timeout errors after bounded retries."""


class AdzunaMalformedResponseError(AdzunaError):
    """Raised when Adzuna returns invalid JSON or unexpected structure."""


class AdzunaAPIError(AdzunaError):
    """Raised for other non-success HTTP status codes."""


class AdzunaClient:
    """Thin, defensive client for the Adzuna Jobs Search REST API."""

    BASE_URL = "https://api.adzuna.com/v1/api/jobs"

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self._settings = settings
        self._http_client = http_client
        self._sleep = sleep_fn

    def search_jobs(
        self,
        query: str,
        location: str,
        country: str | None = None,
        results_per_page: int = 50,
        page: int = 1,
        max_days_old: int | None = None,
        full_time: bool | None = None,
        permanent: bool | None = None,
    ) -> AdzunaSearchResponse:
        """Search Adzuna job advertisements.

        Credentials are passed as query parameters to Adzuna, but are never
        included in raised exceptions or return values.
        """
        if not self._settings.has_adzuna_credentials():
            raise AdzunaConfigError(
                "Adzuna credentials are not configured. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
            )

        country_code = (country or self._settings.adzuna_default_country or "gb").strip().lower()
        endpoint = f"{self.BASE_URL}/{country_code}/search/{max(1, page)}"

        params: dict[str, str | int] = {
            "app_id": self._settings.adzuna_app_id or "",
            "app_key": self._settings.adzuna_app_key or "",
            "what": query.strip(),
            "where": location.strip(),
            "results_per_page": min(max(1, results_per_page), 50),
            "content-type": "application/json",
        }
        if max_days_old is not None and max_days_old > 0:
            params["max_days_old"] = max_days_old
        if full_time is True:
            params["full_time"] = 1
        if permanent is True:
            params["permanent"] = 1

        payload = self._request_with_retries(endpoint=endpoint, params=params)
        return self._parse_response(payload, country_code=country_code)

    def _request_with_retries(self, endpoint: str, params: dict[str, str | int]) -> dict[str, Any]:
        """Execute GET request with bounded retries for transient 429/5xx/network errors."""
        max_retries = max(0, self._settings.http_max_retries)
        last_error: AdzunaError | None = None

        for attempt in range(max_retries + 1):
            try:
                response = self._do_get(endpoint=endpoint, params=params)
            except httpx.TimeoutException as exc:
                last_error = AdzunaNetworkError(
                    f"Adzuna request timed out after {self._settings.http_timeout_seconds}s on {endpoint}."
                )
                if attempt < max_retries:
                    self._sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from exc
            except httpx.RequestError as exc:
                last_error = AdzunaNetworkError(
                    f"Network error contacting Adzuna endpoint {endpoint}: {type(exc).__name__}."
                )
                if attempt < max_retries:
                    self._sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from exc

            status = response.status_code
            if status in (401, 403):
                raise AdzunaAuthError(
                    f"Adzuna authentication failed (HTTP {status}). Verify ADZUNA_APP_ID and ADZUNA_APP_KEY."
                )
            if status == 429:
                last_error = AdzunaRateLimitError(
                    "Adzuna rate limit exceeded (HTTP 429). Please wait and try again."
                )
                if attempt < max_retries:
                    self._sleep(1.0 * (attempt + 1))
                    continue
                raise last_error
            if 500 <= status < 600:
                last_error = AdzunaAPIError(
                    f"Adzuna server error (HTTP {status}) on {endpoint}."
                )
                if attempt < max_retries:
                    self._sleep(0.5 * (attempt + 1))
                    continue
                raise last_error
            if status >= 400:
                raise AdzunaAPIError(
                    f"Adzuna returned HTTP {status} for {endpoint}."
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise AdzunaMalformedResponseError(
                    f"Adzuna returned invalid JSON from {endpoint}."
                ) from exc

            if not isinstance(data, dict) or "results" not in data or not isinstance(data["results"], list):
                raise AdzunaMalformedResponseError(
                    f"Adzuna response from {endpoint} is missing a valid 'results' list."
                )
            return data

        assert last_error is not None
        raise last_error

    def _do_get(self, endpoint: str, params: dict[str, str | int]) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.get(endpoint, params=params)
        with httpx.Client(timeout=self._settings.http_timeout_seconds) as client:
            return client.get(endpoint, params=params)

    def _parse_response(self, data: dict[str, Any], country_code: str) -> AdzunaSearchResponse:
        raw_count = data.get("count", 0)
        try:
            total_count = max(0, int(raw_count))
        except (TypeError, ValueError):
            total_count = 0

        currency = COUNTRY_CURRENCY_MAP.get(country_code, "USD")
        postings: list[JobPosting] = []

        for idx, item in enumerate(data["results"]):
            if not isinstance(item, dict):
                continue
            posting_id = str(item.get("id") or f"{country_code}-unknown-{idx}")
            title = str(item.get("title") or "").strip()
            if not title:
                continue

            company_obj = item.get("company")
            company = (
                str(company_obj.get("display_name") or "Undisclosed").strip()
                if isinstance(company_obj, dict)
                else "Undisclosed"
            )
            location_obj = item.get("location")
            location = (
                str(location_obj.get("display_name") or "").strip()
                if isinstance(location_obj, dict)
                else ""
            )

            created_dt: datetime | None = None
            created_raw = item.get("created")
            if isinstance(created_raw, str) and created_raw.strip():
                try:
                    created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                except ValueError:
                    created_dt = None

            postings.append(
                JobPosting(
                    id=posting_id,
                    title=title,
                    company=company or "Undisclosed",
                    location=location,
                    description=str(item.get("description") or "").strip(),
                    created=created_dt,
                    salary_min=_to_optional_float(item.get("salary_min")),
                    salary_max=_to_optional_float(item.get("salary_max")),
                    salary_is_predicted=str(item.get("salary_is_predicted", "0")).strip() in {"1", "true", "True"},
                    contract_time=_to_optional_str(item.get("contract_time")),
                    contract_type=_to_optional_str(item.get("contract_type")),
                    country_code=country_code,
                    currency=currency,
                    redirect_url=_to_optional_str(item.get("redirect_url")),
                )
            )

        return AdzunaSearchResponse(total_count=total_count, postings=postings)


def _to_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
        return num if num > 0 else None
    except (TypeError, ValueError):
        return None


def _to_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
