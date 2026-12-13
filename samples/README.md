# Sample Runs

This directory contains **live end-to-end** runs generated against the Adzuna Jobs API and Google Gemini (`gemini-3.5-flash-lite`).

**Live Demo Video:** https://drive.google.com/file/d/1XLejJ0wRfcOLW5GST19wzTrYuA4sJ9uJ/view?usp=drive_link

1. **`data-analyst-london-direct/`** — Clear request (`"Data Analyst, London, UK"`), routed directly to planning and search without a clarification pause.
   - `brief.json`
   - `brief.md`
   - `clarifications.json`
2. **`data-analyst-bangalore-direct/`** — Clear request (`"Data Analyst, Bangalore"`), routed directly to planning and search without a clarification pause.
   - `brief.json`
   - `brief.md`
   - `clarifications.json`
3. **`engineer-texas-with-clarification/`** — Ambiguous request (`"Engineer, Texas"`), paused via LangGraph `interrupt()`, and resumed on the same `thread_id` with clarification.
   - `brief.json`
   - `brief.md`
   - `clarifications.json`
