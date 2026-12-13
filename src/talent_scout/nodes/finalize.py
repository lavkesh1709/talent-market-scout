"""Ending nodes. M5: `finalize_no_data`. M8 adds `finalize` for a full brief.

Both write outputs/<thread_id>/brief.json and brief.md.
"""

from pathlib import Path

from langchain_core.runnables import RunnableConfig

import talent_scout.config as settings
from talent_scout.llm import get_gateway
from talent_scout.models import Brief, RunNotes
from talent_scout.render import render_markdown
from talent_scout.state import State
from talent_scout.tools import adzuna_tool


def finalize_no_data(state: State, config: RunnableConfig) -> dict:
    """No relevant postings (or nothing searchable): an honest insufficient_data brief with
    no outlook and no recommendations (D8), saying WHY there is no data.

    LangGraph passes the run config (which holds thread_id) to a parameter named `config`.
    """
    request = state.get("request")
    brief = Brief(
        status="insufficient_data",
        role=(request.role if request and request.role else state.get("raw_request", "")) or "unknown role",
        location=(request.location_text if request and request.location_text else "unknown location"),
        summary=no_data_reason(state),
        run_notes=build_run_notes(state),
    )
    markdown = render_markdown(brief)
    path = write_outputs(brief, markdown, config)
    print(f"-> finalize_no_data: {brief.summary} (saved to {path})")
    return {"final_brief": brief, "markdown": markdown}


def no_data_reason(state: State) -> str:
    """Distinguish 'cannot search', 'API unavailable' and 'no results' (D8, edge cases 6, 8, 17)."""
    errors = state.get("errors", [])
    if "search_plan" not in state:  # intake ended the run before any search
        detail = errors[-1] if errors else "The request could not be turned into a search."
        return f"No search was run. {detail}"
    api_errors = [e for e in errors if e.startswith("ERROR: Adzuna") or "call limit for this run" in e]
    if api_errors and not state.get("jobs_raw"):
        return f"The job data source was unavailable, so no postings could be analysed ({api_errors[-1]})."
    steps = len(state.get("broaden_log", []))
    found = len(state.get("jobs_unique", []))
    return (
        f"No relevant postings were found ({found} postings fetched, none matched the role) "
        f"after {steps} broadening step(s). Try a more common job title or a wider location."
    )


def build_run_notes(state: State) -> RunNotes:
    counts = state.get("counts", {})
    return RunNotes(
        questions_asked=state.get("clarifications", []),
        assumptions=state.get("assumptions", []),
        postings_found=counts.get("found", 0),
        postings_after_dedupe=counts.get("unique", 0),
        postings_relevant=counts.get("relevant", 0),
        postings_analysed=counts.get("analysed", 0),
        broaden_steps=state.get("broaden_log", []),
        batches_failed=state.get("batches_failed", 0),
        llm_calls=get_gateway().calls,
        adzuna_calls=adzuna_tool.calls_used(),
        warnings=state.get("errors", []),
    )


def write_outputs(brief: Brief, markdown: str, run_config: RunnableConfig) -> Path:
    thread_id = run_config.get("configurable", {}).get("thread_id", "no-thread")
    folder = Path(settings.OUTPUT_DIR) / str(thread_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(markdown, encoding="utf-8")
    return folder
