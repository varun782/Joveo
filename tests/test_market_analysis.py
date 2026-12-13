"""Unit tests for deterministic Python analytics, batching, salary normalization, and skill merging."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from talent_market_scout.market_analysis import (
    canonicalize_skill,
    chunk_postings_for_llm,
    compute_market_metrics,
    deduplicate_postings,
    is_posting_relevant,
)
from talent_market_scout.models import ExtractedPostingEvidence, JobPosting


def _posting(
    pid: str,
    title: str = "Data Analyst",
    company: str = "Acme",
    description: str = "SQL and Postgres experience.",
    salary_min: float | None = None,
    salary_max: float | None = None,
    predicted: bool = False,
    currency: str = "GBP",
    days_ago: int = 3,
) -> JobPosting:
    return JobPosting(
        id=pid,
        title=title,
        company=company,
        location="London, UK",
        description=description,
        created=datetime.now(timezone.utc) - timedelta(days=days_ago),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=predicted,
        currency=currency,
    )


def test_skill_alias_merging_and_once_per_posting_counting() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("postgresql") == "PostgreSQL"
    assert canonicalize_skill("PowerBI") == "Power BI"

    postings = [_posting("1"), _posting("2")]
    evidence = {
        "1": ExtractedPostingEvidence(posting_id="1", skills=["Postgres", "PostgreSQL", "SQL"]),
        "2": ExtractedPostingEvidence(posting_id="2", skills=["PostgreSQL", "Python"]),
    }
    metrics = compute_market_metrics(postings, evidence, target_currency="GBP")
    skill_map = {s.skill: s for s in metrics["top_skills"]}

    assert skill_map["PostgreSQL"].posting_count == 2
    assert skill_map["PostgreSQL"].evidence_ids == ["1", "2"]
    assert skill_map["SQL"].posting_count == 1
    assert skill_map["Python"].posting_count == 1


def test_salary_normalization_hourly_predicted_and_missing() -> None:
    postings = [
        _posting("1", salary_min=40000, salary_max=50000, predicted=False),  # 45,000 annual
        _posting("2", salary_min=25, salary_max=25, predicted=False, description="£25 per hour"),  # 25 * 2080 = 52,000
        _posting("3", salary_min=60000, salary_max=70000, predicted=True),  # excluded (predicted)
        _posting("4", salary_min=None, salary_max=None),  # missing
        _posting("5", salary_min=5000, salary_max=5000, description="unclear unit"),  # incompatible
    ]
    evidence = {
        "2": ExtractedPostingEvidence(posting_id="2", skills=[], pay_period_hint="hourly"),
    }
    metrics = compute_market_metrics(postings, evidence, target_currency="GBP")
    comp = metrics["compensation"]

    assert comp.disclosed_count == 2
    assert comp.predicted_excluded_count == 1
    assert comp.incompatible_excluded_count == 1
    assert comp.disclosure_rate_pct == 40.0
    assert comp.median_annual == 48500.0
    assert comp.evidence_ids == ["1", "2"]


def test_chunk_postings_respects_200_cap_and_description_length() -> None:
    many_short = [_posting(str(i), description="Short desc") for i in range(250)]
    batches = chunk_postings_for_llm(many_short, max_postings_per_batch=200, max_chars_per_batch=100000)
    assert len(batches) == 2
    assert len(batches[0]) == 200
    assert len(batches[1]) == 50

    long_posts = [_posting(str(i), description="x" * 800) for i in range(60)]
    long_batches = chunk_postings_for_llm(long_posts, max_postings_per_batch=200, max_chars_per_batch=24000)
    assert len(long_batches) >= 2
    assert all(len(b) < 60 for b in long_batches)


def test_deduplicate_and_relevance_filter() -> None:
    p1 = _posting("1", title="Data Analyst", company="Acme")
    p1_dup = _posting("1", title="Data Analyst", company="Acme")
    p2_sig_dup = _posting("99", title="Data Analyst", company="Acme")
    p3_irrelevant = _posting("3", title="Senior Chef", description="Kitchen duties")

    relevant = [p for p in [p1, p1_dup, p2_sig_dup, p3_irrelevant] if is_posting_relevant(p, ["Data Analyst"])]
    deduped = deduplicate_postings(relevant)
    assert [p.id for p in deduped] == ["1"]
