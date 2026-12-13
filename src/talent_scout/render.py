"""Brief -> Markdown, rendered by code from the JSON (D16), never by a second LLM call.

M5 renders the run notes and the insufficient-data brief; M8 adds insights, stats and recommendations.
"""

from talent_scout.models import Brief, RunNotes


def render_markdown(brief: Brief) -> str:
    lines = [f"# Market brief: {brief.role} in {brief.location}", ""]
    if brief.status == "insufficient_data":
        lines += ["**Status:** insufficient data: no brief could be produced.", ""]
    lines += [brief.summary, ""]
    lines += render_run_notes(brief.run_notes)
    return "\n".join(lines).rstrip() + "\n"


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
