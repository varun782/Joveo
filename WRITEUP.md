# Talent Market Scout Agent - Write-up

**Live Demo Video:** [Watch the end-to-end walkthrough](https://drive.google.com/file/d/1czwmL-B1b_j6lht8g1EfPhMmLDAZJMW6/view?usp=drive_link)

## 1. Architecture and State Design

The agent is a LangGraph `StateGraph` (`source/talent_market_scout/scout_workflow.py`) backed by `MemorySaver` and a typed `ScoutState` dictionary.

My main design rule was to split LLM work from math:
- **What Gemini does:** Parses the user's request, checks if the role or location is too broad, picks arguments for the `search_adzuna_jobs` tool, extracts skills and pay-period hints from posting batches (`<= 200` postings and `<= 24,000` chars per batch), and writes the 2-3 sentence summary.
- **What Python does:** Filters irrelevant titles, deduplicates postings, merges skill aliases (like `Postgres` into `PostgreSQL`) once per posting, converts hourly/daily pay to annual, drops Adzuna-predicted salaries, computes medians and middle 50% ranges, assigns confidence tags, and builds the final `MarketBrief` Pydantic model.

`ScoutState` holds the original request, normalized `HiringRequest`, routing flags (`is_clear`, `missing_fields`), `clarification_history`, `SearchPlan`, deduplicated `collected_postings`, `broadening_attempts`, per-posting `extracted_evidence`, `failed_batches`, `analysis_summary`, and the final `MarketBrief` + Markdown string. Keeping raw postings and `evidence_ids` in state makes it easy to trace any number in the brief back to the exact Adzuna job IDs.

## 2. Human-in-the-Loop (Pause and Resume)

If `intake` sees a generic role (like `"Engineer"`) or a broad location (like `"Texas"`), `route_after_intake` sends the run to `clarify`. That node calls LangGraph's `interrupt()` with 1 to 3 questions and saves the state under the session `thread_id`.

In `source/talent_market_scout/cli.py`, the CLI sees `"__interrupt__"` in the result, prints the questions, waits for the user's input, and calls `app.invoke(Command(resume=answer), config=config)` on the same `thread_id`. If the answer is still missing a role or city, the graph asks again for the missing piece up to `MAX_CLARIFICATION_ATTEMPTS = 2`, then exits cleanly via `abort_run` instead of guessing or looping forever.

## 3. Failure Modes

- **Truncated descriptions:** Adzuna's search endpoint returns short snippets rather than full job descriptions, so secondary skills that appear lower in a posting can be missed.
- **Messy salary data:** Many postings omit pay or only include Adzuna-estimated salaries (`salary_is_predicted=1`). I exclude predicted salaries and leave the recommended salary band `Unspecified` when fewer than 5 postings disclose real pay.
- **Static FX rates and pay-period guesses:** Hourly and daily rates are annualized using 2,080 hours/year and 260 days/year, and cross-currency conversion uses static rates. Both are listed in `RunNotes.assumptions`.
- **Demand vs. supply:** Job ads only show how many openings employers posted, not how many qualified candidates are available in that city.

## 4. What I Would Build Next

1. **Persistent checkpointer:** Swap `MemorySaver` for SQLite or Postgres so paused runs survive process restarts, and add a LangGraph `Store` for saved currency/market defaults.
2. **Parallel batch extraction:** Use LangGraph's `Send` API to run >200-posting batches concurrently instead of sequentially.
3. **Small web UI:** Add a FastAPI backend with a simple form that handles `interrupt()` / `Command(resume=...)` and lets the user review the `SearchPlan` before fetching.
