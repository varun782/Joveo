"""Render a Pydantic-validated MarketBrief into clean, client-ready Markdown."""

from __future__ import annotations

from talent_market_scout.models import MarketBrief


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render Markdown directly from the validated MarketBrief object."""
    lines: list[str] = []
    lines.append(f"# Talent Market Brief: {brief.role} — {brief.location}")
    lines.append("")
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Hiring Outlook")
    lines.append(f"**{brief.hiring_outlook}** — {brief.hiring_outlook_reason}")
    lines.append("")

    lines.append("## Key Insights")
    for insight in brief.insights:
        ev = f" | Evidence IDs: {', '.join(insight.evidence_ids[:5])}" if insight.evidence_ids else ""
        lines.append(
            f"- **[{insight.confidence}] {insight.dimension}** "
            f"({insight.supporting_postings} postings): {insight.finding}{ev}"
        )
    lines.append("")

    lines.append("## Recommendations")
    lines.append(f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}")
    lines.append(f"- **Recommended Salary Band:** {brief.recommendations.salary_band}")
    skills_str = (
        ", ".join(brief.recommendations.top_skills_to_lead_with)
        if brief.recommendations.top_skills_to_lead_with
        else "None identified"
    )
    lines.append(f"- **Top Skills to Lead With:** {skills_str}")
    lines.append("")

    lines.append("## Compensation Breakdown")
    comp = brief.compensation
    lines.append(
        f"- **Employer-Disclosed Salary Rate:** {comp.disclosure_rate_pct}% "
        f"({comp.disclosed_count} postings, excluding {comp.predicted_excluded_count} predicted "
        f"and {comp.incompatible_excluded_count} incompatible)"
    )
    if comp.median_annual is not None and comp.p25_annual is not None and comp.p75_annual is not None:
        lines.append(
            f"- **Annualized Median ({comp.currency}):** {comp.currency} {comp.median_annual:,.0f} "
            f"(Middle 50%: {comp.currency} {comp.p25_annual:,.0f} – {comp.currency} {comp.p75_annual:,.0f})"
        )
    else:
        lines.append(f"- **Annualized Median ({comp.currency}):** Insufficient employer-disclosed data")
    lines.append("")

    if brief.top_employers:
        lines.append("## Top Hiring Employers")
        for employer, count in brief.top_employers:
            lines.append(f"- {employer}: {count} postings")
        lines.append("")

    if brief.top_skills:
        lines.append("## Top Requested Skills")
        for s in brief.top_skills[:10]:
            lines.append(f"- **{s.skill}**: {s.posting_count} postings ({s.share_pct}%)")
        lines.append("")

    lines.append("## Run Notes & Methodology")
    rn = brief.run_notes
    lines.append(
        f"- **Postings:** {rn.postings_fetched} fetched, {rn.postings_relevant} relevant, "
        f"{rn.postings_analyzed} analyzed ({rn.failed_batches} failed batches), "
        f"{rn.broadening_attempts} broadening attempts."
    )
    if rn.questions_and_answers:
        lines.append("- **Clarifications:**")
        for turn in rn.questions_and_answers:
            qs = " / ".join(turn.questions)
            lines.append(f"  - Q: {qs}")
            lines.append(f"    A: {turn.answer}")
    else:
        lines.append("- **Clarifications:** None required (request was clear).")

    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")

    if rn.limitations:
        lines.append("- **Limitations:**")
        for lim in rn.limitations:
            lines.append(f"  - {lim}")

    lines.append("")
    return "\n".join(lines)
