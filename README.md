# Talent Market Scout Agent

A CLI agent built with Python, LangGraph, LangChain, Pydantic, Google Gemini, and the Adzuna Jobs API. It takes a hiring request, asks clarifying questions when the role or location is too broad, searches real job postings via model tool-calling, and outputs a structured market brief in JSON and Markdown.

**Live Demo Video:** [Watch the end-to-end walkthrough](https://drive.google.com/file/d/1czwmL-B1b_j6lht8g1EfPhMmLDAZJMW6/view?usp=drive_link)

## Graph Flow

```mermaid
flowchart TD
    START([START]) --> intake[intake: parse & check clarity]
    intake -->|clear| plan_search[plan_search: draft SearchPlan]
    intake -->|vague| clarify[clarify: interrupt & resume]
    clarify -->|still vague & attempts < 2| clarify
    clarify -->|max attempts reached| abort_run[abort_run: clean exit]
    clarify -->|clear| plan_search
    abort_run --> END([END])
    plan_search --> fetch_postings[fetch_postings: Gemini tool call + dedupe]
    fetch_postings -->|postings < threshold & retries < 2| broaden_search[broaden_search: widen titles / dates]
    broaden_search --> fetch_postings
    fetch_postings -->|enough postings or max retries| analyze_postings[analyze_postings: LLM batches + Python stats]
    analyze_postings --> write_brief[write_brief: Pydantic MarketBrief + Markdown]
    write_brief --> END
```

## Setup

1. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install the package and test dependencies:
   ```powershell
   pip install -e ".[dev]"
   ```
3. Create `.env` from `.env.example` and add your keys:
   ```powershell
   Copy-Item .env.example .env
   ```
   Required in `.env`:
   - `ADZUNA_APP_ID`
   - `ADZUNA_APP_KEY`
   - `GOOGLE_API_KEY`
   - `GEMINI_MODEL` (defaults to `gemini-3.5-flash-lite`)

## Running the CLI

Clear request (skips clarification):
```powershell
.\.venv\Scripts\python.exe -m talent_market_scout.cli "Data Analyst, London, UK" --save-dir samples/data-analyst-london-direct
```

Ambiguous request (pauses for clarification, then resumes on the same thread):
```powershell
.\.venv\Scripts\python.exe -m talent_market_scout.cli "Engineer, Texas" --save-dir samples/engineer-texas-with-clarification
```
When prompted, enter a specific role and city, for example:
```text
Software Engineer in Austin, Texas
```

Run the offline test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Confidence Thresholds

- **High:** 15 or more supporting postings (for compensation: 10+ employer-disclosed postings and at least 40% disclosure rate).
- **Medium:** 5 to 14 supporting postings (for compensation: 5 to 9 employer-disclosed postings).
- **Low:** Fewer than 5 supporting postings (directional only).

## Known Limitations

- Job postings reflect employer demand only and give limited evidence about candidate supply.
- Adzuna search results return truncated job descriptions, which can miss skills mentioned later in the full ad.
- Adzuna-predicted salaries (`salary_is_predicted=1`) are excluded from employer-disclosed pay stats; hourly/daily rates are annualized at 2,080 hours/year and 260 days/year.
- Cross-currency conversion uses static reference FX rates listed in `RunNotes.assumptions`.
