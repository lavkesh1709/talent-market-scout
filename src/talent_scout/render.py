"""Brief -> Markdown, rendered by code from the JSON (D16), never by a second LLM call,
so the Markdown can never disagree with brief.json."""

from talent_scout.budget import describe as describe_budget
from talent_scout.models import Brief, EvidencePosting, MarketStats, RunNotes, SkillCount


def render_markdown(brief: Brief) -> str:
    lines = [f"# Market brief: {brief.role} in {brief.location}", ""]
    if brief.status == "insufficient_data":
        lines += ["**Status:** insufficient data: no brief could be produced.", "", brief.summary, ""]
        return "\n".join(lines + render_run_notes(brief.run_notes)).rstrip() + "\n"

    lines += [brief.summary, ""]
    if brief.hiring_outlook:
        lines += [f"**Hiring outlook: {brief.hiring_outlook.label}.** {brief.hiring_outlook.reason}", ""]
        if brief.hiring_outlook.basis:
            lines += ["Decided by code from: " + "; ".join(brief.hiring_outlook.basis) + ".", ""]
        lines += ["_The outlook is advice inferred from job-posting (demand) data only; there is no data on "
                  "candidate supply or on how pay compares with the wider market._", ""]

    lines += ["## Insights", ""]
    postings = {p.id: p for p in brief.evidence}
    for insight in brief.insights:
        lines.append(f"- {insight.statement} _({insight.confidence} confidence, {insight.n_postings} postings)_")
        examples = [example_link(postings[i]) for i in insight.evidence_ids if i in postings]
        if examples:
            lines.append(f"  - Examples: {'; '.join(examples)}")
    lines.append("")

    if brief.recommendations:
        rec, band = brief.recommendations, brief.recommendations.salary_band
        pay = (f"{money(band.low)} to {money(band.high)} {band.currency} a year ({band.basis})"
               if band.low is not None and band.high is not None else band.basis)
        lines += ["## Recommendations", "",
                  f"- **Job title to advertise:** {rec.job_title}",
                  f"- **Salary band:** {pay}",
                  f"- **Skills to ask for:** {', '.join(rec.top_skills) if rec.top_skills else 'none seen in 2 or more postings'}"]
        if brief.stats and brief.stats.budget:
            lines.append(f"- **Budget check:** {describe_budget(brief.stats.budget)}")
        lines.append("")

    if brief.stats:
        lines += render_stats(brief.stats, brief.skill_counts, brief.run_notes.postings_analysed)
    lines += render_run_notes(brief.run_notes)
    return "\n".join(lines).rstrip() + "\n"


def render_stats(s: MarketStats, skills: list[SkillCount], n_analysed: int) -> list[str]:
    lines = ["## Market data", "",
             f"- Relevant postings: {s.n_relevant} (of {s.n_unique} unique, {s.n_found} found)"]
    if s.median_age_days is not None:
        lines.append(f"- Median posting age: {s.median_age_days:g} days; posted in the last 14 days: {percent(s.share_posted_last_14d)}; "
                     f"older than 30 days: {percent(s.share_older_30d)}")
    sal = s.salary
    if sal.median is not None:
        lines.append(f"- Salary ({sal.currency} a year, {sal.n_disclosed} disclosed): median {money(sal.median)}, "
                     f"middle 50% {money(sal.p25)} to {money(sal.p75)}")
    else:
        lines.append("- Salary: not disclosed in these postings")
    not_annual = f"; {sal.n_not_annual} non-annual figures left out" if sal.n_not_annual else ""
    lines.append(f"- Pay disclosed in {percent(sal.disclosure_share)} of postings; "
                 f"{sal.n_predicted_excluded} Adzuna salary estimates excluded{not_annual}")
    if s.top_employers:
        employers = ", ".join(f"{name} ({n})" for name, n in s.top_employers)
        lines.append(f"- Top employers: {employers}; top 5 share {percent(s.employer_concentration_top5)}")
    lines.append("")

    if skills:
        lines += [f"### Skills mentioned (of {n_analysed} postings analysed; descriptions are short snippets, so these are lower bounds)",
                  "", "| Skill | Postings | Share |", "|---|---|---|"]
        lines += [f"| {c.skill} | {c.count} | {percent(c.share)} |" for c in skills]
        lines.append("")
    return lines


def render_run_notes(notes: RunNotes) -> list[str]:
    lines = ["## Run notes", ""]
    lines.append(
        f"- Postings: {notes.postings_found} found, {notes.postings_after_dedupe} after dedupe, "
        f"{notes.postings_relevant} relevant, {notes.postings_analysed} analysed"
    )
    for qa in notes.questions_asked:
        lines.append(f"- Asked: {qa.question} Answer: {qa.answer or '(no answer)'}")
    lines += [f"- Assumption: {a}" for a in notes.assumptions]
    lines += [f"- Broadened: {step}" for step in notes.broaden_steps]
    if notes.batches_failed:
        lines.append(f"- Analysis batches skipped: {notes.batches_failed}")
    lines += [f"- Warning: {w}" for w in notes.warnings]
    lines.append(f"- LLM calls used: {notes.llm_calls}; Adzuna calls used: {notes.adzuna_calls}")
    return lines


def example_link(posting: EvidencePosting) -> str:
    """'[Data Analyst, Acme](url)': a real ad the reader can open to check the insight."""
    label = f"{posting.title}, {posting.company}" if posting.company else posting.title
    label = label.replace("[", "(").replace("]", ")")  # keep Markdown link syntax intact
    return f"[{label}]({posting.url})" if posting.url else label


def money(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def percent(share: float | None) -> str:
    return "n/a" if share is None else f"{round(share * 100)}%"
