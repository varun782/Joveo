"""Deterministic Python analytics, batching, salary normalization, and skill merging."""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from talent_market_scout.models import (
    CompensationSummary,
    ExtractedPostingEvidence,
    JobPosting,
    MarketInsight,
    SkillCount,
)

# Confidence thresholds (documented in README and RunNotes):
# - High: >= 15 supporting postings (for compensation: >= 10 disclosed & >= 40% disclosure rate)
# - Medium: 5..14 supporting postings (for compensation: 5..9 disclosed)
# - Low: < 5 supporting postings
HIGH_CONFIDENCE_MIN = 15
MEDIUM_CONFIDENCE_MIN = 5

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "sql": "SQL",
    "tsql": "SQL",
    "t-sql": "SQL",
    "pl/sql": "SQL",
    "python": "Python",
    "py": "Python",
    "r": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "looker": "Looker",
    "git": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "java": "Java",
    "go": "Go",
    "golang": "Go",
    "c#": "C#",
    "c++": "C++",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "etl": "ETL",
    "terraform": "Terraform",
    "linux": "Linux",
}

# Approximate static FX rates to USD for cross-currency normalization when needed.
# Documented in RunNotes assumptions whenever conversion is applied.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "INR": 0.012,
    "SGD": 0.74,
    "CHF": 1.13,
}

HOURS_PER_YEAR = 2080.0
DAYS_PER_YEAR = 260.0
MONTHS_PER_YEAR = 12.0


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize skill spelling variants (e.g. 'Postgres' -> 'PostgreSQL')."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip())
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def chunk_postings_for_llm(
    postings: list[JobPosting],
    max_postings_per_batch: int = 200,
    max_chars_per_batch: int = 24000,
) -> list[list[JobPosting]]:
    """Split postings into batches <= 200 items, shrinking batches for long descriptions."""
    if not postings:
        return []

    cap = min(max(1, max_postings_per_batch), 200)
    batches: list[list[JobPosting]] = []
    current_batch: list[JobPosting] = []
    current_chars = 0

    for posting in postings:
        approx_chars = len(posting.title) + len(posting.description[:800]) + 120
        if current_batch and (
            len(current_batch) >= cap or current_chars + approx_chars > max_chars_per_batch
        ):
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(posting)
        current_chars += approx_chars

    if current_batch:
        batches.append(current_batch)
    return batches


def is_posting_relevant(posting: JobPosting, role_terms: list[str]) -> bool:
    """Check whether a posting title or description matches the requested role."""
    if not role_terms:
        return True
    haystack = f"{posting.title} {posting.description[:400]}".lower()
    for term in role_terms:
        tokens = [tok for tok in re.findall(r"[a-z0-9+#]+", term.lower()) if len(tok) > 1]
        if not tokens:
            continue
        if all(tok in haystack for tok in tokens):
            return True
        if len(tokens) >= 2 and sum(1 for tok in tokens if tok in posting.title.lower()) >= len(tokens) - 1:
            return True
    return False


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate postings by ID first, then by (title, company, location)."""
    seen_ids: set[str] = set()
    seen_sigs: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for posting in postings:
        if posting.id in seen_ids:
            continue
        sig = (
            posting.title.strip().lower(),
            posting.company.strip().lower(),
            posting.location.strip().lower(),
        )
        if sig in seen_sigs and sig[0]:
            continue
        seen_ids.add(posting.id)
        seen_sigs.add(sig)
        unique.append(posting)
    return unique


def confidence_for_count(count: int) -> Literal["High", "Medium", "Low"]:
    """Map supporting posting count to High / Medium / Low confidence."""
    if count >= HIGH_CONFIDENCE_MIN:
        return "High"
    if count >= MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


def _detect_pay_period(
    posting: JobPosting,
    hint: str | None,
    raw_value: float,
) -> Literal["annual", "hourly", "daily", "monthly", "incompatible"]:
    # Guardrail: values already at annual scale should never be multiplied by 2080/260/12.
    annual_floor = 150000 if posting.currency == "INR" else 12000
    if raw_value >= annual_floor:
        return "annual"

    if hint in {"hourly", "daily", "monthly", "annual"}:
        return hint  # type: ignore[return-value]

    text = f"{posting.title} {posting.description[:500]}".lower()
    if any(k in text for k in ("per hour", "/hr", "/hour", "hourly")):
        return "hourly"
    if any(k in text for k in ("per day", "/day", "day rate", "daily rate")):
        return "daily"
    if any(k in text for k in ("per month", "/month", "monthly")):
        return "monthly"

    # Magnitude heuristics when no explicit unit is present
    if posting.currency == "INR":
        if raw_value < 2000:
            return "hourly"
        if raw_value < 10000:
            return "daily"
        if raw_value < 120000:
            return "monthly"
        return "annual"

    if raw_value < 200:
        return "hourly"
    if raw_value < 1500:
        return "daily"
    if raw_value < 12000:
        return "incompatible"
    return "annual"


def _convert_currency(amount: float, from_curr: str, to_curr: str) -> float | None:
    if from_curr == to_curr:
        return amount
    if from_curr not in FX_TO_USD or to_curr not in FX_TO_USD:
        return None
    usd = amount * FX_TO_USD[from_curr]
    return usd / FX_TO_USD[to_curr]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = pos - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


def compute_market_metrics(
    postings: list[JobPosting],
    extracted_evidence: dict[str, ExtractedPostingEvidence],
    target_currency: str,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute all deterministic market statistics from postings and LLM-extracted evidence."""
    now = now_utc or datetime.now(timezone.utc)
    total = len(postings)

    # 1. Recency
    last_7d = 0
    last_14d = 0
    last_30d = 0
    for p in postings:
        if p.created is None:
            continue
        created = p.created if p.created.tzinfo else p.created.replace(tzinfo=timezone.utc)
        age = now - created
        if age <= timedelta(days=7):
            last_7d += 1
        if age <= timedelta(days=14):
            last_14d += 1
        if age <= timedelta(days=30):
            last_30d += 1

    # 2. Top employers
    employer_counts = Counter(
        p.company.strip()
        for p in postings
        if p.company and p.company.strip().lower() not in {"undisclosed", "unknown", ""}
    )
    top_employers = employer_counts.most_common(5)

    # 3. Skills (counted once per posting, aliases merged)
    skill_postings: dict[str, set[str]] = defaultdict(set)
    for p in postings:
        ev = extracted_evidence.get(p.id)
        if ev is None:
            continue
        unique_for_posting = {canonicalize_skill(s) for s in ev.skills if canonicalize_skill(s)}
        for skill in unique_for_posting:
            skill_postings[skill].add(p.id)

    denominator = max(1, len(extracted_evidence)) if extracted_evidence else max(1, total)
    top_skills: list[SkillCount] = []
    for skill, ids in sorted(skill_postings.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        count = len(ids)
        top_skills.append(
            SkillCount(
                skill=skill,
                posting_count=count,
                share_pct=round((count / denominator) * 100.0, 1),
                evidence_ids=sorted(ids)[:10],
            )
        )

    # 4. Compensation normalization
    disclosed_annuals: list[float] = []
    salary_evidence_ids: list[str] = []
    predicted_excluded = 0
    incompatible_excluded = 0
    used_annualized_hourly = False
    used_annualized_daily = False
    used_fx_conversion = False

    for p in postings:
        if p.salary_min is None and p.salary_max is None:
            continue
        if p.salary_is_predicted:
            predicted_excluded += 1
            continue

        if p.salary_min is not None and p.salary_max is not None:
            midpoint = (p.salary_min + p.salary_max) / 2.0
        else:
            midpoint = p.salary_min if p.salary_min is not None else (p.salary_max or 0.0)

        ev = extracted_evidence.get(p.id)
        period = _detect_pay_period(p, ev.pay_period_hint if ev else None, midpoint)
        if period == "incompatible":
            incompatible_excluded += 1
            continue
        if period == "hourly":
            annual = midpoint * HOURS_PER_YEAR
            used_annualized_hourly = True
        elif period == "daily":
            annual = midpoint * DAYS_PER_YEAR
            used_annualized_daily = True
        elif period == "monthly":
            annual = midpoint * MONTHS_PER_YEAR
        else:
            annual = midpoint

        converted = _convert_currency(annual, p.currency, target_currency)
        if converted is None:
            incompatible_excluded += 1
            continue
        if p.currency != target_currency:
            used_fx_conversion = True

        disclosed_annuals.append(round(converted, 2))
        salary_evidence_ids.append(p.id)

    disclosed_count = len(disclosed_annuals)
    disclosure_rate_pct = round((disclosed_count / total) * 100.0, 1) if total > 0 else 0.0

    median_annual: float | None = None
    p25_annual: float | None = None
    p75_annual: float | None = None
    if disclosed_annuals:
        sorted_vals = sorted(disclosed_annuals)
        median_annual = round(statistics.median(sorted_vals), 0)
        p25_annual = round(_percentile(sorted_vals, 0.25), 0)
        p75_annual = round(_percentile(sorted_vals, 0.75), 0)

    comp = CompensationSummary(
        currency=target_currency,
        pay_period="annual",
        disclosed_count=disclosed_count,
        predicted_excluded_count=predicted_excluded,
        incompatible_excluded_count=incompatible_excluded,
        disclosure_rate_pct=disclosure_rate_pct,
        median_annual=median_annual,
        p25_annual=p25_annual,
        p75_annual=p75_annual,
        evidence_ids=salary_evidence_ids[:15],
    )

    assumptions: list[str] = [
        f"Confidence thresholds: High >= {HIGH_CONFIDENCE_MIN} postings, Medium = {MEDIUM_CONFIDENCE_MIN}-{HIGH_CONFIDENCE_MIN - 1} postings, Low < {MEDIUM_CONFIDENCE_MIN} postings.",
    ]
    if used_annualized_hourly:
        assumptions.append("Hourly pay rates were annualized assuming 2,080 hours/year (40 hrs/week x 52 weeks).")
    if used_annualized_daily:
        assumptions.append("Daily pay rates were annualized assuming 260 working days/year (5 days/week x 52 weeks).")
    if used_fx_conversion:
        assumptions.append(f"Cross-currency salaries were normalized to {target_currency} using static reference FX rates.")
    if predicted_excluded > 0:
        assumptions.append(f"Excluded {predicted_excluded} Adzuna-predicted salaries from employer-disclosed pay statistics.")
    if incompatible_excluded > 0:
        assumptions.append(f"Excluded {incompatible_excluded} postings with ambiguous or incompatible pay units.")

    # 5. Hiring outlook
    outlook, outlook_reason = determine_hiring_outlook(
        total_postings=total,
        top_employers=top_employers,
        disclosure_rate_pct=disclosure_rate_pct,
    )

    # 6. Structured insights with confidence tags & evidence IDs
    insights: list[MarketInsight] = []
    all_ids = [p.id for p in postings[:10]]
    employer_summary = (
        ", ".join(f"{name} ({cnt})" for name, cnt in top_employers[:3])
        if top_employers
        else "no named employers disclosed"
    )
    insights.append(
        MarketInsight(
            dimension="Demand & volume",
            finding=(
                f"Found {total} unique relevant postings ({last_7d} in last 7 days, {last_30d} in last 30 days); "
                f"top hiring employers: {employer_summary}."
            ),
            confidence=confidence_for_count(total),
            supporting_postings=total,
            evidence_ids=all_ids,
        )
    )

    if disclosed_count > 0 and median_annual is not None:
        comp_conf: Literal["High", "Medium", "Low"] = (
            "High"
            if disclosed_count >= 10 and disclosure_rate_pct >= 40.0
            else ("Medium" if disclosed_count >= 5 else "Low")
        )
        insights.append(
            MarketInsight(
                dimension="Compensation",
                finding=(
                    f"{disclosure_rate_pct}% ({disclosed_count}/{total}) disclosed employer pay; "
                    f"annualized median is {target_currency} {median_annual:,.0f} "
                    f"(middle 50%: {target_currency} {p25_annual:,.0f} - {p75_annual:,.0f})."
                ),
                confidence=comp_conf,
                supporting_postings=disclosed_count,
                evidence_ids=salary_evidence_ids[:10],
            )
        )
    else:
        insights.append(
            MarketInsight(
                dimension="Compensation",
                finding=f"0 of {total} relevant postings disclosed non-predicted employer salary.",
                confidence="Low",
                supporting_postings=0,
                evidence_ids=[],
            )
        )

    if top_skills:
        lead = ", ".join(f"{s.skill} ({s.posting_count})" for s in top_skills[:5])
        insights.append(
            MarketInsight(
                dimension="Skills",
                finding=f"Most-requested skills across analyzed postings: {lead}.",
                confidence=confidence_for_count(top_skills[0].posting_count),
                supporting_postings=top_skills[0].posting_count,
                evidence_ids=top_skills[0].evidence_ids[:10],
            )
        )
    else:
        insights.append(
            MarketInsight(
                dimension="Skills",
                finding="Insufficient successfully analyzed postings to rank required skills.",
                confidence="Low",
                supporting_postings=0,
                evidence_ids=[],
            )
        )

    return {
        "total_postings": total,
        "recency": {"last_7d": last_7d, "last_14d": last_14d, "last_30d": last_30d},
        "top_employers": top_employers,
        "top_skills": top_skills,
        "compensation": comp,
        "insights": insights,
        "assumptions": assumptions,
        "hiring_outlook": outlook,
        "hiring_outlook_reason": outlook_reason,
    }


def determine_hiring_outlook(
    total_postings: int,
    top_employers: list[tuple[str, int]],
    disclosure_rate_pct: float,
) -> tuple[Literal["Favourable", "Competitive", "Hard to fill"], str]:
    """Select exactly one hiring outlook with a concise, evidence-based reason."""
    if total_postings == 0:
        return (
            "Hard to fill",
            "Zero matching postings found in this market; local talent pool and active benchmarks are very thin.",
        )
    if total_postings >= 35 and len(top_employers) >= 3:
        return (
            "Competitive",
            f"High active demand ({total_postings} postings across multiple employers) means pay transparency and ad clarity matter.",
        )
    if total_postings < 8:
        return (
            "Hard to fill",
            f"Low local posting volume ({total_postings} postings) suggests a niche market where sourcing may take longer.",
        )
    if disclosure_rate_pct >= 50.0:
        return (
            "Favourable",
            f"Moderate demand ({total_postings} postings) with strong pay transparency ({disclosure_rate_pct}%) supports standard recruiting.",
        )
    return (
        "Competitive",
        f"Active demand ({total_postings} postings) with {disclosure_rate_pct}% salary disclosure requires competitive positioning.",
    )
