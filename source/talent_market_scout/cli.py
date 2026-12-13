"""Terminal CLI for Talent Market Scout with LangGraph interrupt/resume support."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from talent_market_scout.adzuna_client import AdzunaClient
from talent_market_scout.config import Settings, load_settings
from talent_market_scout.gemini_client import create_gemini_llm
from talent_market_scout.scout_workflow import ScoutState, build_scout_graph


def run_cli_session(
    request_text: str,
    *,
    settings: Settings,
    adzuna_client: AdzunaClient | None = None,
    llm: Any | None = None,
    input_fn: Any = input,
    output_fn: Any = print,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a full CLI session, pausing on LangGraph interrupt() and resuming on the same thread."""
    client = adzuna_client or AdzunaClient(settings=settings)
    model = llm if llm is not None else create_gemini_llm(settings=settings)
    app = build_scout_graph(settings=settings, adzuna_client=client, llm=model)

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: ScoutState = {
        "raw_request": request_text,
        "hiring_request": {  # type: ignore[typeddict-item]
            "raw_request": request_text,
            "role": "",
            "location": "",
            "country_code": settings.adzuna_default_country,
        },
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

    result = app.invoke(initial_state, config=config)

    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_payload = result["__interrupt__"][0].value
        questions = interrupt_payload.get("questions", [])
        attempt = interrupt_payload.get("attempt", 1)

        output_fn(f"\n[Clarification needed — attempt {attempt}]")
        for idx, q in enumerate(questions, start=1):
            output_fn(f"  {idx}. {q}")
        answer = input_fn("Your answer: ")
        result = app.invoke(Command(resume=answer), config=config)

    markdown = result.get("rendered_markdown", "")
    if markdown:
        output_fn("\n" + markdown)

    if save_dir is not None and result.get("final_brief") is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        brief = result["final_brief"]
        (save_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (save_dir / "brief.md").write_text(markdown, encoding="utf-8")
        qa_records = [turn.model_dump(mode="json") for turn in brief.run_notes.questions_and_answers]
        (save_dir / "clarifications.json").write_text(json.dumps(qa_records, indent=2), encoding="utf-8")

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", nargs="?", help="Hiring request, e.g. 'Data Analyst, London, UK'")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional directory to save brief.json and brief.md")
    args = parser.parse_args(argv)

    settings = load_settings()
    if not settings.has_adzuna_credentials():
        print("Error: ADZUNA_APP_ID and ADZUNA_APP_KEY must be configured in .env.", file=sys.stderr)
        return 1
    if not settings.has_google_credentials():
        print("Error: GOOGLE_API_KEY must be configured in .env.", file=sys.stderr)
        return 1

    request_text = args.request or input("Enter hiring request (role and location): ").strip()
    if not request_text:
        print("Error: Hiring request cannot be empty.", file=sys.stderr)
        return 1

    run_cli_session(request_text, settings=settings, save_dir=args.save_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
