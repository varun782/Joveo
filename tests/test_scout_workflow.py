"""End-to-end LangGraph workflow tests with mocked Adzuna and Gemini providers."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command

from talent_market_scout.adzuna_client import AdzunaClient
from talent_market_scout.config import Settings
from talent_market_scout.models import BatchExtractionResult, ExtractedPostingEvidence
from talent_market_scout.scout_workflow import BriefSummaryOutput, IntakeAssessment, build_scout_graph


class FakeStructuredLLM:
    """Deterministic structured-output stub for unit tests."""

    def __init__(self, schema: type, fail_batch_calls: bool = False) -> None:
        self.schema = schema
        self.fail_batch_calls = fail_batch_calls

    def invoke(self, messages: list[Any]) -> Any:
        text = "\n".join(str(getattr(m, "content", "")) for m in messages)
        if self.schema is IntakeAssessment:
            if "User answer:" in text:
                user_ans = text.split("User answer:", 1)[1]
                if "Austin" in user_ans and "Backend" in user_ans:
                    return IntakeAssessment(
                        role="Backend Software Engineer",
                        location="Austin, Texas",
                        country_code="us",
                        currency="USD",
                        is_clear=True,
                    )
                if "still not sure" in user_ans.lower() or "anywhere" in user_ans.lower():
                    return IntakeAssessment(
                        role="Engineer",
                        location="Texas",
                        country_code="us",
                        is_clear=False,
                        missing_fields=["role", "location"],
                        clarification_questions=["Please name a specific engineering discipline and city."],
                    )
            if "Data Analyst, London, UK" in text:
                return IntakeAssessment(
                    role="Data Analyst",
                    location="London, UK",
                    country_code="gb",
                    currency="GBP",
                    is_clear=True,
                )
            if "Engineer, Texas" in text:
                return IntakeAssessment(
                    role="Engineer",
                    location="Texas",
                    country_code="us",
                    currency="USD",
                    is_clear=False,
                    missing_fields=["role", "location"],
                    clarification_questions=[
                        "What type of engineer are you hiring (e.g., Backend Software Engineer, Civil Engineer)?",
                        "Which city in Texas should we target (e.g., Austin, Dallas, Houston)?",
                    ],
                )
            return IntakeAssessment(role="Data Analyst", location="London, UK", country_code="gb", is_clear=True)

        if self.schema is BatchExtractionResult:
            if self.fail_batch_calls:
                raise RuntimeError("Simulated LLM batch failure")
            import re

            ids = re.findall(r"'posting_id': '([^']+)'", text)
            return BatchExtractionResult(
                items=[
                    ExtractedPostingEvidence(
                        posting_id=pid,
                        is_relevant=True,
                        skills=["SQL", "Postgres", "Python"],
                    )
                    for pid in ids
                ]
            )

        if self.schema is BriefSummaryOutput:
            return BriefSummaryOutput(summary="Test executive summary grounded in collected postings.")

        raise ValueError(f"Unsupported schema: {self.schema}")


class FakeToolBoundLLM:
    """Stub for llm.bind_tools([search_tool])."""

    def invoke(self, messages: list[Any]) -> AIMessage:
        text = str(messages[-1].content)
        country = "us" if "country: us" in text else "gb"
        location = "Austin, Texas" if "Austin" in text else "London, UK"
        query = "Backend Software Engineer" if "Backend Software Engineer" in text else "Data Analyst"
        max_days_old = 60 if "max_days_old: 60" in text else 30
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "query": query,
                        "location": location,
                        "country": country,
                        "max_days_old": max_days_old,
                        "results_per_page": 50,
                        "page": 1,
                    },
                }
            ],
        )


class FakeChatModel:
    """Fake ChatGoogleGenerativeAI supporting with_structured_output and bind_tools."""

    def __init__(self, fail_batch_calls: bool = False) -> None:
        self.fail_batch_calls = fail_batch_calls
        self.bound_tool_calls_count = 0

    def with_structured_output(self, schema: type) -> FakeStructuredLLM:
        return FakeStructuredLLM(schema=schema, fail_batch_calls=self.fail_batch_calls)

    def bind_tools(self, tools: list[Any]) -> FakeToolBoundLLM:
        self.bound_tool_calls_count += 1
        return FakeToolBoundLLM()


def _make_mock_adzuna(settings: Settings, count: int = 16, role_title: str = "Data Analyst") -> AdzunaClient:
    def handler(_: httpx.Request) -> httpx.Response:
        results = [
            {
                "id": f"job-{i}",
                "title": role_title,
                "company": {"display_name": f"Company {i}"},
                "location": {"display_name": "London, UK"},
                "description": "Looking for SQL, Postgres, and Python.",
                "created": datetime.now(timezone.utc).isoformat(),
                "salary_min": 45000 + (i * 500),
                "salary_max": 55000 + (i * 500),
                "salary_is_predicted": "0",
            }
            for i in range(count)
        ]
        # Add one duplicate and one irrelevant posting
        if count > 0:
            results.append(results[0])
            results.append(
                {
                    "id": "irrelevant-1",
                    "title": "Pastry Chef",
                    "company": {"display_name": "Bakery"},
                    "location": {"display_name": "London, UK"},
                    "description": "Bake bread.",
                    "created": datetime.now(timezone.utc).isoformat(),
                }
            )
        return httpx.Response(200, json={"count": count, "results": results})

    transport = httpx.MockTransport(handler)
    return AdzunaClient(settings=settings, http_client=httpx.Client(transport=transport), sleep_fn=lambda _: None)


def _initial_state(raw_request: str) -> dict[str, Any]:
    return {
        "raw_request": raw_request,
        "hiring_request": {"raw_request": raw_request, "role": "", "location": "", "country_code": "gb"},
        "is_clear": False,
        "missing_fields": [],
        "clarification_questions": [],
        "clarification_history": [],
        "clarification_attempts": 0,
        "aborted_reason": None,
        "search_plan": None,
        "collected_postings": [],
        "total_fetched_raw": 0,
        "broadening_attempts": 0,
        "broadening_notes": [],
        "search_error": None,
        "extracted_evidence": {},
        "analyzed_posting_ids": [],
        "failed_batches": 0,
        "analysis_summary": {},
        "final_brief": None,
        "rendered_markdown": "",
    }


def test_clear_request_runs_end_to_end_without_interrupt(configured_settings: Settings) -> None:
    llm = FakeChatModel()
    adzuna = _make_mock_adzuna(configured_settings, count=16, role_title="Data Analyst")
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke(_initial_state("Data Analyst, London, UK"), config=config)

    assert "__interrupt__" not in result
    assert llm.bound_tool_calls_count == 1
    brief = result["final_brief"]
    assert brief is not None
    assert brief.role == "Data Analyst"
    assert brief.run_notes.postings_relevant == 16
    assert brief.run_notes.broadening_attempts == 0
    assert brief.compensation.disclosed_count == 16


def test_ambiguous_request_pauses_and_resumes_same_thread(configured_settings: Settings) -> None:
    llm = FakeChatModel()
    adzuna = _make_mock_adzuna(configured_settings, count=16, role_title="Backend Software Engineer")
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = app.invoke(_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in paused
    questions = paused["__interrupt__"][0].value["questions"]
    assert 1 <= len(questions) <= 3

    resumed = app.invoke(Command(resume="Backend Software Engineer, Austin, Texas"), config=config)
    assert "__interrupt__" not in resumed
    brief = resumed["final_brief"]
    assert brief is not None
    assert brief.role == "Backend Software Engineer"
    assert brief.location == "Austin, Texas"
    assert len(brief.run_notes.questions_and_answers) == 1


def test_vague_followup_terminates_cleanly_after_bounded_attempts(configured_settings: Settings) -> None:
    llm = FakeChatModel()
    adzuna = _make_mock_adzuna(configured_settings, count=16)
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused1 = app.invoke(_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in paused1

    paused2 = app.invoke(Command(resume="still not sure, anywhere"), config=config)
    assert "__interrupt__" in paused2

    ended = app.invoke(Command(resume="still not sure, anywhere"), config=config)
    assert "__interrupt__" not in ended
    assert ended["aborted_reason"] is not None
    assert "Unable to proceed" in ended["aborted_reason"]
    assert ended["final_brief"] is None


def test_broadening_runs_at_most_twice_when_results_are_thin(configured_settings: Settings) -> None:
    llm = FakeChatModel()
    adzuna = _make_mock_adzuna(configured_settings, count=3, role_title="Data Analyst")
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke(_initial_state("Data Analyst, London, UK"), config=config)
    brief = result["final_brief"]
    assert brief is not None
    assert brief.run_notes.broadening_attempts == 2
    assert brief.run_notes.postings_relevant == 3
    assert "Unspecified" in brief.recommendations.salary_band
    assert any("Evidence is thin" in lim for lim in brief.run_notes.limitations)


def test_zero_results_does_not_crash(configured_settings: Settings) -> None:
    llm = FakeChatModel()
    adzuna = _make_mock_adzuna(configured_settings, count=0, role_title="Data Analyst")
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke(_initial_state("Data Analyst, London, UK"), config=config)
    brief = result["final_brief"]
    assert brief is not None
    assert brief.run_notes.postings_relevant == 0
    assert brief.hiring_outlook == "Hard to fill"
    assert brief.run_notes.broadening_attempts == 2


def test_more_than_200_postings_and_failed_batch_handling(configured_settings: Settings) -> None:
    llm = FakeChatModel(fail_batch_calls=True)
    adzuna = _make_mock_adzuna(configured_settings, count=210, role_title="Data Analyst")
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke(_initial_state("Data Analyst, London, UK"), config=config)
    brief = result["final_brief"]
    assert brief is not None
    assert brief.run_notes.postings_relevant == 210
    assert brief.run_notes.failed_batches == 2
    assert brief.run_notes.postings_analyzed == 0
    assert any("failed" in lim.lower() for lim in brief.run_notes.limitations)


def test_adzuna_provider_failure_handled_gracefully(configured_settings: Settings) -> None:
    def failing_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    adzuna = AdzunaClient(
        settings=configured_settings,
        http_client=httpx.Client(transport=httpx.MockTransport(failing_handler)),
        sleep_fn=lambda _: None,
    )
    llm = FakeChatModel()
    app = build_scout_graph(configured_settings, adzuna, llm)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke(_initial_state("Data Analyst, London, UK"), config=config)
    brief = result["final_brief"]
    assert brief is not None
    assert any("rate limit" in lim.lower() for lim in brief.run_notes.limitations)
