"""LangChain @tool wrapper around the Adzuna Jobs API client."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from talent_market_scout.adzuna_client import AdzunaClient, AdzunaError


def build_adzuna_search_tool(client: AdzunaClient) -> BaseTool:
    """Create a LangChain @tool bound to a specific AdzunaClient instance."""

    @tool("search_adzuna_jobs")
    def search_adzuna_jobs(
        query: str,
        location: str,
        country: str = "gb",
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
    ) -> dict[str, Any]:
        """Search real job advertisements on Adzuna for a job title query and location.

        Args:
            query: Job title or keywords to search (e.g. "Data Analyst").
            location: City, region, or area (e.g. "London" or "Austin, Texas").
            country: Two-letter Adzuna country code ("gb", "us", "in", etc.).
            max_days_old: Maximum age of postings in days (e.g. 30, 60, 90).
            results_per_page: Number of postings per page (1 to 50).
            page: 1-based page number to fetch.
        """
        try:
            response = client.search_jobs(
                query=query,
                location=location,
                country=country,
                max_days_old=max_days_old,
                results_per_page=results_per_page,
                page=page,
            )
            return {
                "ok": True,
                "total_count": response.total_count,
                "postings": [p.model_dump(mode="json") for p in response.postings],
            }
        except AdzunaError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "total_count": 0,
                "postings": [],
            }

    return search_adzuna_jobs
