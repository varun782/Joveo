"""Pydantic data models for requests, postings, analysis, and the final market brief."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Structured representation of the user's hiring request."""

    raw_request: str = Field(..., description="Original natural-language hiring request.")
    role: str = Field(default="", description="Normalized target job role/title.")
    location: str = Field(default="", description="Normalized target city/region/country.")
    country_code: str = Field(default="gb", description="Two-letter Adzuna country code (e.g. gb, us, in).")
    seniority: str | None = Field(default=None, description="Optional seniority level (e.g. Junior, Senior).")
    work_mode: str | None = Field(default=None, description="Optional work mode (remote, hybrid, on-site).")
    currency: str | None = Field(default=None, description="Preferred reporting currency (e.g. GBP, USD, INR).")


class ClarificationTurn(BaseModel):
    """One round of clarification questions and the user's response."""

    questions: list[str] = Field(..., description="1 to 3 targeted clarifying questions.")
    answer: str = Field(default="", description="User's response to the clarifying questions.")


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling the jobs API."""

    title_variants: list[str] = Field(..., min_length=1, description="Job title queries to search.")
    location: str = Field(..., description="Location string passed to the jobs API.")
    country_code: str = Field(default="gb", description="Adzuna country code.")
    max_days_old: int = Field(default=30, ge=1, le=90, description="Lookback window in days.")
    target_postings: int = Field(default=50, ge=10, le=250, description="Target number of postings to collect.")
    rationale: str = Field(default="", description="Brief explanation of the search plan.")


class JobPosting(BaseModel):
    """Normalized job advertisement returned by Adzuna."""

    id: str = Field(..., description="Unique posting identifier.")
    title: str = Field(..., description="Job title.")
    company: str = Field(default="Undisclosed", description="Hiring employer name.")
    location: str = Field(default="", description="Display location.")
    description: str = Field(default="", description="Job description snippet or full text.")
    created: datetime | None = Field(default=None, description="Posting creation timestamp (UTC).")
    salary_min: float | None = Field(default=None, description="Raw minimum salary from API.")
    salary_max: float | None = Field(default=None, description="Raw maximum salary from API.")
    salary_is_predicted: bool = Field(
        default=False,
        description="True when Adzuna estimates salary rather than employer-disclosed pay.",
    )
    contract_time: str | None = Field(default=None, description="full_time or part_time if provided.")
    contract_type: str | None = Field(default=None, description="permanent or contract if provided.")
    country_code: str = Field(default="gb", description="Adzuna country code.")
    currency: str = Field(default="GBP", description="Currency inferred from the Adzuna country endpoint.")
    redirect_url: str | None = Field(default=None, description="Public posting URL.")


class AdzunaSearchResponse(BaseModel):
    """Response wrapper from a single Adzuna search request."""

    total_count: int = Field(default=0, description="Total matching jobs reported by Adzuna.")
    postings: list[JobPosting] = Field(default_factory=list, description="Parsed job postings on this page.")


class ExtractedPostingEvidence(BaseModel):
    """Structured evidence extracted by the LLM for a single job posting."""

    posting_id: str = Field(..., description="ID of the analyzed job posting.")
    is_relevant: bool = Field(default=True, description="Whether the posting matches the target role.")
    skills: list[str] = Field(default_factory=list, description="Normalized technical and domain skills.")
    seniority_signal: str | None = Field(default=None, description="Detected seniority if mentioned.")
    work_mode_signal: str | None = Field(default=None, description="Detected remote/hybrid/on-site signal.")
    pay_period_hint: Literal["annual", "hourly", "daily", "monthly", "unknown"] = Field(
        default="unknown",
        description="Pay period hint if salary text appears in the snippet/title.",
    )


class BatchExtractionResult(BaseModel):
    """Structured LLM output for a batch of job postings."""

    items: list[ExtractedPostingEvidence] = Field(default_factory=list)


class ConfidenceLevel(str):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class MarketInsight(BaseModel):
    """Single evidence-backed finding in the market brief."""

    dimension: Literal["Demand & volume", "Compensation", "Skills"]
    finding: str = Field(..., description="Specific, traceable finding.")
    confidence: Literal["High", "Medium", "Low"]
    supporting_postings: int = Field(..., ge=0, description="Number of postings backing this finding.")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Sample of posting IDs supporting this finding for traceability.",
    )


class SkillCount(BaseModel):
    """Skill frequency count across unique postings."""

    skill: str
    posting_count: int = Field(..., ge=1)
    share_pct: float = Field(..., ge=0.0, le=100.0)
    evidence_ids: list[str] = Field(default_factory=list)


class CompensationSummary(BaseModel):
    """Normalized compensation statistics from employer-disclosed postings."""

    currency: str
    pay_period: Literal["annual"] = "annual"
    disclosed_count: int = Field(default=0, ge=0)
    predicted_excluded_count: int = Field(default=0, ge=0)
    incompatible_excluded_count: int = Field(default=0, ge=0)
    disclosure_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    median_annual: float | None = Field(default=None)
    p25_annual: float | None = Field(default=None)
    p75_annual: float | None = Field(default=None)
    evidence_ids: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the client."""

    suggested_job_title: str
    salary_band: str = Field(
        default="Unspecified (insufficient employer-disclosed salary evidence)",
        description="Recommended salary band, or Unspecified if evidence is insufficient.",
    )
    top_skills_to_lead_with: list[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    """Audit trail of clarifications, assumptions, counts, and limitations."""

    questions_and_answers: list[ClarificationTurn] = Field(default_factory=list)
    postings_fetched: int = Field(default=0, ge=0)
    postings_relevant: int = Field(default=0, ge=0)
    postings_analyzed: int = Field(default=0, ge=0)
    failed_batches: int = Field(default=0, ge=0)
    broadening_attempts: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final Pydantic-validated Talent Market Scout brief."""

    role: str
    location: str
    summary: str = Field(..., description="Two- to three-sentence market summary.")
    insights: list[MarketInsight] = Field(default_factory=list)
    top_employers: list[tuple[str, int]] = Field(default_factory=list)
    top_skills: list[SkillCount] = Field(default_factory=list)
    compensation: CompensationSummary
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str = Field(..., description="One-line reason for the hiring outlook.")
    run_notes: RunNotes
