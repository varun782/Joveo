"""LangGraph StateGraph for the Talent Market Scout Agent."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from talent_market_scout.adzuna_client import AdzunaClient
from talent_market_scout.brief_renderer import render_brief_markdown
from talent_market_scout.config import Settings
from talent_market_scout.market_analysis import (
    chunk_postings_for_llm,
    compute_market_metrics,
    deduplicate_postings,
    is_posting_relevant,
)
from talent_market_scout.models import (
    BatchExtractionResult,
    ClarificationTurn,
    ExtractedPostingEvidence,
    HiringRequest,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from talent_market_scout.search_tools import build_adzuna_search_tool

logger = logging.getLogger(__name__)

MAX_CLARIFICATION_ATTEMPTS = 2
MAX_BROADENING_ATTEMPTS = 2

ALLOWED_CHECKPOINT_MODELS: tuple[tuple[str, str], ...] = (
    ("talent_market_scout.models", "HiringRequest"),
    ("talent_market_scout.models", "ClarificationTurn"),
    ("talent_market_scout.models", "SearchPlan"),
    ("talent_market_scout.models", "JobPosting"),
    ("talent_market_scout.models", "ExtractedPostingEvidence"),
    ("talent_market_scout.models", "MarketBrief"),
    ("talent_market_scout.models", "MarketInsight"),
    ("talent_market_scout.models", "SkillCount"),
    ("talent_market_scout.models", "CompensationSummary"),
    ("talent_market_scout.models", "Recommendations"),
    ("talent_market_scout.models", "RunNotes"),
)


def create_checkpointer() -> MemorySaver:
    """Create a MemorySaver with explicit msgpack allowlisting for project models."""
    return MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS)
    )

VAGUE_ROLES = {
    "",
    "engineer",
    "developer",
    "programmer",
    "analyst",
    "manager",
    "consultant",
    "designer",
    "architect",
    "intern",
    "associate",
    "specialist",
    "director",
}

BROAD_LOCATIONS = {
    "",
    "texas",
    "california",
    "florida",
    "illinois",
    "ohio",
    "india",
    "uk",
    "united kingdom",
    "usa",
    "us",
    "united states",
    "canada",
    "australia",
    "germany",
    "remote",
}

COUNTRY_DEFAULT_CURRENCY = {
    "gb": "GBP",
    "us": "USD",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
}


class ScoutState(TypedDict):
    """Typed LangGraph state for Talent Market Scout.

    Fields:
        raw_request: Original natural-language hiring request from the user.
        hiring_request: Normalized role, location, country_code, and optional preferences.
        is_clear: Routing flag indicating whether role and location are specific enough.
        missing_fields: List of required fields that are still missing or vague (e.g. ["role", "location"]).
        clarification_questions: 1-3 targeted questions for the current HITL pause.
        clarification_history: Ordered list of ClarificationTurn records (questions + answers).
        clarification_attempts: Number of clarification rounds completed so far (bounded at 2).
        aborted_reason: Non-empty message when the run ends early due to unresolved missing info.
        search_plan: Structured SearchPlan (title variants, location, date window, target count).
        collected_postings: Deduplicated relevant JobPosting items across pages and attempts.
        total_fetched_raw: Total raw postings returned by the API before relevance/dedupe filtering.
        broadening_attempts: Number of search broadening retries executed after the initial search (max 2).
        broadening_notes: Human-readable notes describing each broadening step.
        search_error: Non-fatal API error message captured during tool execution, if any.
        extracted_evidence: Mapping of posting_id -> ExtractedPostingEvidence from LLM batches.
        analyzed_posting_ids: Set-like list of posting IDs from batches that succeeded.
        failed_batches: Count of LLM extraction batches that failed (never counted as analyzed).
        analysis_summary: Deterministic Python metrics (counts, recency, employers, skills, pay).
        final_brief: Pydantic-validated MarketBrief object.
        rendered_markdown: Markdown report rendered directly from final_brief.
    """

    raw_request: str
    hiring_request: HiringRequest
    is_clear: bool
    missing_fields: list[str]
    clarification_questions: list[str]
    clarification_history: list[ClarificationTurn]
    clarification_attempts: int
    aborted_reason: str | None
    search_plan: SearchPlan | None
    collected_postings: list[JobPosting]
    total_fetched_raw: int
    broadening_attempts: int
    broadening_notes: list[str]
    search_error: str | None
    extracted_evidence: dict[str, ExtractedPostingEvidence]
    analyzed_posting_ids: list[str]
    failed_batches: int
    analysis_summary: dict[str, Any]
    final_brief: MarketBrief | None
    rendered_markdown: str


class IntakeAssessment(BaseModel):
    """Structured LLM output for parsing and validating a hiring request."""

    role: str = Field(default="", description="Normalized specific job title, or empty/generic if vague.")
    location: str = Field(default="", description="Normalized city/region, or empty if vague.")
    country_code: str = Field(default="gb", description="Two-letter Adzuna country code (gb, us, in, ca, au, etc.).")
    seniority: str | None = Field(default=None)
    work_mode: str | None = Field(default=None)
    currency: str | None = Field(default=None)
    is_clear: bool = Field(default=False, description="True only if both role specialization and specific city/area are clear.")
    missing_fields: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list, max_length=3)


class BriefSummaryOutput(BaseModel):
    """Structured LLM output for the 2-3 sentence executive summary."""

    summary: str = Field(..., description="2-3 concise sentences grounded strictly in the provided metrics.")


def _infer_country_code(location: str, default_country: str) -> str:
    loc = location.lower()
    if any(k in loc for k in ("uk", "london", "manchester", "birmingham", "edinburgh", "bristol", "leeds")):
        return "gb"
    if any(k in loc for k in ("india", "bengaluru", "bangalore", "mumbai", "delhi", "hyderabad", "pune", "chennai")):
        return "in"
    if any(
        k in loc
        for k in (
            "usa",
            "united states",
            "texas",
            "austin",
            "dallas",
            "houston",
            "california",
            "san francisco",
            "new york",
            "seattle",
            "chicago",
            "boston",
        )
    ):
        return "us"
    if any(k in loc for k in ("canada", "toronto", "vancouver", "montreal")):
        return "ca"
    if any(k in loc for k in ("australia", "sydney", "melbourne")):
        return "au"
    return default_country


def _heuristic_parse_request(raw: str, default_country: str, default_currency: str) -> HiringRequest:
    parts = [p.strip() for p in re.split(r",|\bin\b", raw, maxsplit=1) if p.strip()]
    role = parts[0] if parts else raw.strip()
    location = parts[1] if len(parts) > 1 else ""
    country = _infer_country_code(raw, default_country)
    currency = COUNTRY_DEFAULT_CURRENCY.get(country, default_currency)
    return HiringRequest(
        raw_request=raw,
        role=role,
        location=location,
        country_code=country,
        currency=currency,
    )


def _check_clarity_guardrails(req: HiringRequest) -> tuple[bool, list[str], list[str]]:
    """Enforce deterministic clarity checks for role and location."""
    missing: list[str] = []
    questions: list[str] = []

    role_norm = re.sub(r"\s+", " ", req.role.strip().lower())
    loc_norm = re.sub(r"\s+", " ", req.location.strip().lower())

    if not role_norm or role_norm in VAGUE_ROLES:
        missing.append("role")
        questions.append(
            f"What specific specialization or job title are you hiring for (e.g., Backend Software Engineer, Data Engineer) instead of '{req.role or 'unspecified'}'?"
        )

    if not loc_norm or loc_norm in BROAD_LOCATIONS:
        missing.append("location")
        questions.append(
            f"Which specific city or metro area should we target (e.g., Austin, TX) rather than '{req.location or 'unspecified'}'?"
        )

    return (len(missing) == 0, missing, questions[:3])


def _merge_answer_heuristically(existing: HiringRequest, answer: str, default_country: str) -> HiringRequest:
    """Merge a user clarification answer into HiringRequest when LLM parsing is unavailable."""
    cleaned = answer.strip()
    if not cleaned:
        return existing

    # If answer contains comma, treat as "Role, Location..."
    if "," in cleaned:
        first, rest = [x.strip() for x in cleaned.split(",", 1)]
        new_role = first if first and first.lower() not in BROAD_LOCATIONS else existing.role
        new_loc = rest if rest else existing.location
    else:
        # Check if answer looks like a location or a role
        lower = cleaned.lower()
        if any(tok in lower for tok in ("engineer", "analyst", "developer", "scientist", "manager", "architect")):
            new_role = cleaned
            new_loc = existing.location
        else:
            new_role = existing.role
            new_loc = cleaned

    country = _infer_country_code(f"{new_loc} {cleaned}", existing.country_code or default_country)
    currency = existing.currency or COUNTRY_DEFAULT_CURRENCY.get(country, "USD")
    return existing.model_copy(
        update={
            "role": new_role,
            "location": new_loc,
            "country_code": country,
            "currency": currency,
        }
    )


def build_scout_graph(
    settings: Settings,
    adzuna_client: AdzunaClient,
    llm: Any,
    checkpointer: Any | None = None,
):
    """Compile and return the Talent Market Scout LangGraph StateGraph."""
    search_tool = build_adzuna_search_tool(adzuna_client)

    def intake_node(state: ScoutState) -> dict[str, Any]:
        raw = state["raw_request"].strip()
        req = _heuristic_parse_request(raw, settings.adzuna_default_country, settings.target_currency)
        llm_questions: list[str] = []

        if llm is not None:
            try:
                structured = llm.with_structured_output(IntakeAssessment)
                assessed: IntakeAssessment = structured.invoke(
                    [
                        SystemMessage(
                            content=(
                                "You parse hiring requests for a Talent Market Scout. "
                                "Extract normalized role, location, two-letter Adzuna country_code (gb, us, in, ca, au), "
                                "and optional seniority/work_mode/currency. "
                                "Mark is_clear=False if the role is generic (like 'Engineer', 'Analyst', 'Manager') "
                                "or the location is too broad (like a whole state 'Texas' or country 'India'/'UK' without a city). "
                                "If unclear, provide 1-3 targeted clarifying questions."
                            )
                        ),
                        HumanMessage(content=f"Hiring request: {raw}"),
                    ]
                )
                req = HiringRequest(
                    raw_request=raw,
                    role=assessed.role.strip() or req.role,
                    location=assessed.location.strip() or req.location,
                    country_code=(assessed.country_code or req.country_code).lower(),
                    seniority=assessed.seniority,
                    work_mode=assessed.work_mode,
                    currency=assessed.currency or COUNTRY_DEFAULT_CURRENCY.get(
                        (assessed.country_code or req.country_code).lower(), settings.target_currency
                    ),
                )
                llm_questions = [q.strip() for q in assessed.clarification_questions if q.strip()][:3]
            except Exception as exc:
                logger.warning("Intake LLM structured output failed, using heuristic parser: %s", type(exc).__name__)

        guard_clear, missing, guard_questions = _check_clarity_guardrails(req)
        is_clear = guard_clear
        questions = guard_questions if not guard_clear else []
        if not is_clear and llm_questions and len(llm_questions) <= 3:
            questions = llm_questions

        return {
            "hiring_request": req,
            "is_clear": is_clear,
            "missing_fields": missing,
            "clarification_questions": questions,
            "clarification_history": state.get("clarification_history", []),
            "clarification_attempts": state.get("clarification_attempts", 0),
            "aborted_reason": None,
            "collected_postings": [],
            "total_fetched_raw": 0,
            "broadening_attempts": 0,
            "broadening_notes": [],
            "search_error": None,
            "extracted_evidence": {},
            "analyzed_posting_ids": [],
            "failed_batches": 0,
        }

    def route_after_intake(state: ScoutState) -> Literal["plan_search", "clarify"]:
        return "plan_search" if state["is_clear"] else "clarify"

    def clarify_node(state: ScoutState) -> dict[str, Any]:
        questions = state["clarification_questions"]
        attempt_num = state.get("clarification_attempts", 0) + 1
        user_response = interrupt(
            {
                "questions": questions,
                "attempt": attempt_num,
                "missing_fields": state.get("missing_fields", []),
            }
        )
        answer_text = str(user_response or "").strip()
        history = list(state.get("clarification_history", []))
        history.append(ClarificationTurn(questions=questions, answer=answer_text))

        current_req = state["hiring_request"]
        updated_req = _merge_answer_heuristically(current_req, answer_text, settings.adzuna_default_country)

        if llm is not None and answer_text:
            try:
                structured = llm.with_structured_output(IntakeAssessment)
                assessed: IntakeAssessment = structured.invoke(
                    [
                        SystemMessage(
                            content=(
                                "Merge the user's clarification answer into the existing hiring request. "
                                "Preserve any already-known details unless the user updated them. "
                                "Mark is_clear=False if role is still generic (e.g. 'Engineer') or location is still broad (e.g. 'Texas')."
                            )
                        ),
                        HumanMessage(
                            content=(
                                f"Existing role: {current_req.role!r}, location: {current_req.location!r}, "
                                f"country: {current_req.country_code!r}.\n"
                                f"Questions asked: {questions}\n"
                                f"User answer: {answer_text}"
                            )
                        ),
                    ]
                )
                updated_req = HiringRequest(
                    raw_request=current_req.raw_request,
                    role=assessed.role.strip() or updated_req.role,
                    location=assessed.location.strip() or updated_req.location,
                    country_code=(assessed.country_code or updated_req.country_code).lower(),
                    seniority=assessed.seniority or current_req.seniority,
                    work_mode=assessed.work_mode or current_req.work_mode,
                    currency=assessed.currency
                    or current_req.currency
                    or COUNTRY_DEFAULT_CURRENCY.get(
                        (assessed.country_code or updated_req.country_code).lower(), settings.target_currency
                    ),
                )
            except Exception as exc:
                logger.warning("Clarify LLM merge failed, using heuristic merge: %s", type(exc).__name__)

        is_clear, missing, follow_up_questions = _check_clarity_guardrails(updated_req)
        if is_clear:
            return {
                "hiring_request": updated_req,
                "is_clear": True,
                "missing_fields": [],
                "clarification_questions": [],
                "clarification_history": history,
                "clarification_attempts": attempt_num,
                "aborted_reason": None,
            }

        if attempt_num >= MAX_CLARIFICATION_ATTEMPTS:
            missing_desc = " and ".join(missing) if missing else "role/location"
            return {
                "hiring_request": updated_req,
                "is_clear": False,
                "missing_fields": missing,
                "clarification_questions": [],
                "clarification_history": history,
                "clarification_attempts": attempt_num,
                "aborted_reason": (
                    f"Unable to proceed after {attempt_num} clarification attempts: "
                    f"specific {missing_desc} is still missing. "
                    "Please re-run with a specific job title and city/metro area."
                ),
            }

        return {
            "hiring_request": updated_req,
            "is_clear": False,
            "missing_fields": missing,
            "clarification_questions": follow_up_questions,
            "clarification_history": history,
            "clarification_attempts": attempt_num,
            "aborted_reason": None,
        }

    def route_after_clarify(state: ScoutState) -> Literal["plan_search", "clarify", "abort_run"]:
        if state.get("aborted_reason"):
            return "abort_run"
        return "plan_search" if state["is_clear"] else "clarify"

    def abort_run_node(state: ScoutState) -> dict[str, Any]:
        reason = state.get("aborted_reason") or "Run ended due to incomplete hiring request."
        return {"rendered_markdown": f"# Run Ended — Clarification Incomplete\n\n{reason}\n"}

    def plan_search_node(state: ScoutState) -> dict[str, Any]:
        req = state["hiring_request"]
        plan = SearchPlan(
            title_variants=[req.role],
            location=req.location,
            country_code=req.country_code,
            max_days_old=30,
            target_postings=50,
            rationale=f"Initial 30-day search for '{req.role}' in '{req.location}' ({req.country_code}).",
        )
        return {"search_plan": plan}

    def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None

        existing = list(state.get("collected_postings", []))
        total_raw = state.get("total_fetched_raw", 0)
        new_postings: list[JobPosting] = []
        search_error: str | None = state.get("search_error")

        if llm is not None:
            llm_with_tools = llm.bind_tools([search_tool])
            prompt = (
                f"Call `search_adzuna_jobs` to fetch job postings for this search plan:\n"
                f"- title_variants: {plan.title_variants}\n"
                f"- location: {plan.location}\n"
                f"- country: {plan.country_code}\n"
                f"- max_days_old: {plan.max_days_old}\n"
                f"- results_per_page: 50\n"
                f"- page: 1\n"
                f"Issue one tool call per title variant."
            )
            try:
                ai_msg = llm_with_tools.invoke(
                    [
                        SystemMessage(content="You are a job search execution agent. Always call search_adzuna_jobs."),
                        HumanMessage(content=prompt),
                    ]
                )
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                for tc in tool_calls:
                    if tc.get("name") == "search_adzuna_jobs":
                        args = tc.get("args", {})
                        res = search_tool.invoke(args)
                        if not res.get("ok"):
                            search_error = res.get("error") or "Adzuna search failed."
                        else:
                            for raw_p in res.get("postings", []):
                                total_raw += 1
                                new_postings.append(JobPosting.model_validate(raw_p))
            except Exception as exc:
                search_error = f"Tool-calling search failed: {type(exc).__name__}: {exc}"
        else:
            for variant in plan.title_variants:
                res = search_tool.invoke(
                    {
                        "query": variant,
                        "location": plan.location,
                        "country": plan.country_code,
                        "max_days_old": plan.max_days_old,
                        "results_per_page": 50,
                        "page": 1,
                    }
                )
                if not res.get("ok"):
                    search_error = res.get("error") or "Adzuna search failed."
                else:
                    for raw_p in res.get("postings", []):
                        total_raw += 1
                        new_postings.append(JobPosting.model_validate(raw_p))

        relevant = [p for p in new_postings if is_posting_relevant(p, plan.title_variants)]
        merged = deduplicate_postings(existing + relevant)
        return {
            "collected_postings": merged,
            "total_fetched_raw": total_raw,
            "search_error": search_error,
        }

    def route_after_fetch(state: ScoutState) -> Literal["analyze_postings", "broaden_search"]:
        if len(state.get("collected_postings", [])) >= settings.min_relevant_postings:
            return "analyze_postings"
        if state.get("broadening_attempts", 0) < MAX_BROADENING_ATTEMPTS:
            return "broaden_search"
        return "analyze_postings"

    def broaden_search_node(state: ScoutState) -> dict[str, Any]:
        plan = state["search_plan"]
        assert plan is not None
        req = state["hiring_request"]
        attempt = state.get("broadening_attempts", 0) + 1
        notes = list(state.get("broadening_notes", []))

        if attempt == 1:
            variants = list(dict.fromkeys([*plan.title_variants, _widen_title(req.role)]))
            new_plan = plan.model_copy(update={"title_variants": variants})
            notes.append(f"Broadening 1: expanded title variants to {variants} while preserving location '{plan.location}'.")
        else:
            new_days = min(90, max(60, plan.max_days_old * 2))
            new_plan = plan.model_copy(update={"max_days_old": new_days})
            notes.append(f"Broadening 2: extended lookback window to {new_days} days in '{plan.location}'.")

        return {
            "search_plan": new_plan,
            "broadening_attempts": attempt,
            "broadening_notes": notes,
        }

    def analyze_postings_node(state: ScoutState) -> dict[str, Any]:
        postings = state.get("collected_postings", [])
        req = state["hiring_request"]
        target_currency = req.currency or settings.target_currency

        extracted: dict[str, ExtractedPostingEvidence] = {}
        analyzed_ids: list[str] = []
        failed_batches = 0

        batches = chunk_postings_for_llm(postings, max_postings_per_batch=200)
        for batch in batches:
            if llm is None:
                for p in batch:
                    extracted[p.id] = ExtractedPostingEvidence(
                        posting_id=p.id,
                        is_relevant=True,
                        skills=_fallback_extract_skills(p),
                    )
                    analyzed_ids.append(p.id)
                continue

            try:
                structured = llm.with_structured_output(BatchExtractionResult)
                compact_items = [
                    {
                        "posting_id": p.id,
                        "title": p.title,
                        "description": p.description[:700],
                    }
                    for p in batch
                ]
                result: BatchExtractionResult = structured.invoke(
                    [
                        SystemMessage(
                            content=(
                                "Extract structured skills, seniority_signal, work_mode_signal, and pay_period_hint "
                                "for each job posting. Return one item per posting_id."
                            )
                        ),
                        HumanMessage(content=f"Target role: {req.role}\nPostings: {compact_items}"),
                    ]
                )
                for item in result.items:
                    extracted[item.posting_id] = item
                    analyzed_ids.append(item.posting_id)
            except Exception as exc:
                logger.warning("LLM batch extraction failed: %s", type(exc).__name__)
                failed_batches += 1

        metrics = compute_market_metrics(
            postings=postings,
            extracted_evidence=extracted,
            target_currency=target_currency,
        )
        return {
            "extracted_evidence": extracted,
            "analyzed_posting_ids": analyzed_ids,
            "failed_batches": failed_batches,
            "analysis_summary": metrics,
        }

    def write_brief_node(state: ScoutState) -> dict[str, Any]:
        req = state["hiring_request"]
        metrics = state["analysis_summary"]
        comp = metrics["compensation"]
        top_skills = metrics["top_skills"]

        if comp.disclosed_count >= 5 and comp.p25_annual is not None and comp.p75_annual is not None:
            salary_band = f"{comp.currency} {comp.p25_annual:,.0f} - {comp.p75_annual:,.0f} per year (middle 50%)"
        else:
            salary_band = "Unspecified (insufficient employer-disclosed salary evidence)"

        fallback_summary = (
            f"We analyzed {metrics['total_postings']} relevant {req.role} postings in {req.location}. "
            f"The market outlook is {metrics['hiring_outlook']}: {metrics['hiring_outlook_reason']} "
            f"Employer salary disclosure is {comp.disclosure_rate_pct}% ({comp.disclosed_count} postings)."
        )
        summary_text = fallback_summary

        if llm is not None:
            try:
                structured = llm.with_structured_output(BriefSummaryOutput)
                res: BriefSummaryOutput = structured.invoke(
                    [
                        SystemMessage(
                            content=(
                                "Write a 2-3 sentence executive summary for a Talent Market Brief. "
                                "Use ONLY the exact numbers provided. Never invent numbers."
                            )
                        ),
                        HumanMessage(
                            content=(
                                f"Role: {req.role}, Location: {req.location}\n"
                                f"Total postings: {metrics['total_postings']}\n"
                                f"Outlook: {metrics['hiring_outlook']} ({metrics['hiring_outlook_reason']})\n"
                                f"Salary disclosure: {comp.disclosure_rate_pct}% ({comp.disclosed_count} postings), "
                                f"Median: {comp.median_annual} {comp.currency}\n"
                                f"Top skills: {[s.skill for s in top_skills[:5]]}"
                            )
                        ),
                    ]
                )
                if res.summary.strip():
                    summary_text = res.summary.strip()
            except Exception as exc:
                logger.warning("Brief summary LLM call failed, using deterministic summary: %s", type(exc).__name__)

        limitations = [
            "Job postings measure employer demand and provide limited evidence about candidate supply.",
        ]
        if metrics["total_postings"] < settings.min_relevant_postings:
            limitations.append(
                f"Evidence is thin ({metrics['total_postings']} relevant postings vs. target {settings.min_relevant_postings}) even after {state.get('broadening_attempts', 0)} broadening attempts."
            )
        if state.get("failed_batches", 0) > 0:
            limitations.append(
                f"{state['failed_batches']} LLM extraction batch(es) failed and were excluded from analyzed counts."
            )
        if state.get("search_error"):
            limitations.append(f"Jobs API notice: {state['search_error']}")

        assumptions = list(metrics["assumptions"]) + list(state.get("broadening_notes", []))

        brief = MarketBrief(
            role=req.role,
            location=req.location,
            summary=summary_text,
            insights=metrics["insights"],
            top_employers=metrics["top_employers"],
            top_skills=top_skills,
            compensation=comp,
            recommendations=Recommendations(
                suggested_job_title=req.role,
                salary_band=salary_band,
                top_skills_to_lead_with=[s.skill for s in top_skills[:5]],
            ),
            hiring_outlook=metrics["hiring_outlook"],
            hiring_outlook_reason=metrics["hiring_outlook_reason"],
            run_notes=RunNotes(
                questions_and_answers=state.get("clarification_history", []),
                postings_fetched=state.get("total_fetched_raw", 0),
                postings_relevant=len(state.get("collected_postings", [])),
                postings_analyzed=len(state.get("analyzed_posting_ids", [])),
                failed_batches=state.get("failed_batches", 0),
                broadening_attempts=state.get("broadening_attempts", 0),
                assumptions=assumptions,
                limitations=limitations,
            ),
        )
        markdown = render_brief_markdown(brief)
        return {"final_brief": brief, "rendered_markdown": markdown}

    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("abort_run", abort_run_node)
    graph.add_node("plan_search", plan_search_node)
    graph.add_node("fetch_postings", fetch_postings_node)
    graph.add_node("broaden_search", broaden_search_node)
    graph.add_node("analyze_postings", analyze_postings_node)
    graph.add_node("write_brief", write_brief_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake)
    graph.add_conditional_edges("clarify", route_after_clarify)
    graph.add_edge("abort_run", END)
    graph.add_edge("plan_search", "fetch_postings")
    graph.add_conditional_edges("fetch_postings", route_after_fetch)
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_edge("analyze_postings", "write_brief")
    graph.add_edge("write_brief", END)

    return graph.compile(checkpointer=checkpointer or create_checkpointer())


def _widen_title(role: str) -> str:
    tokens = role.strip().split()
    if len(tokens) >= 2:
        return " ".join(tokens[-2:])
    return role.strip()


def _fallback_extract_skills(posting: JobPosting) -> list[str]:
    text = f"{posting.title} {posting.description}".lower()
    candidates = [
        "SQL",
        "Python",
        "PostgreSQL",
        "MySQL",
        "Tableau",
        "Power BI",
        "Excel",
        "AWS",
        "GCP",
        "Azure",
        "Docker",
        "Kubernetes",
        "React",
        "TypeScript",
        "JavaScript",
        "Java",
        "Go",
    ]
    found: list[str] = []
    for skill in candidates:
        if re.search(rf"\b{re.escape(skill.lower())}\b", text):
            found.append(skill)
    return found
