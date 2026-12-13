"""`dedupe` (code) and `filter_relevance` (LLM on titles only, with a code fallback)."""

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout import config, stats
from talent_scout.llm import LLMError, get_gateway
from talent_scout.models import Job, RelevanceResult
from talent_scout.prompts import RELEVANCE_SYSTEM, RELEVANCE_USER
from talent_scout.state import State


def dedupe_node(state: State) -> dict:
    raw = state.get("jobs_raw", [])
    unique = stats.dedupe(raw)
    print(f"-> dedupe: {len(raw)} raw, {len(unique)} unique")
    return {"jobs_unique": unique, "counts": {"found": len(raw), "unique": len(unique)}}


def filter_relevance(state: State) -> dict:
    """Keep postings whose title is the requested role. 'Enough postings' is measured on this list."""
    jobs = state.get("jobs_unique", [])
    request = state["request"]
    variants = state["search_plan"].title_variants
    update: dict = {}

    # Relevance is judged against the role the user asked for, never against broadened search titles:
    # broadening widens the search ("clinical data analyst" -> "data analyst"), not the definition of a match.
    role_names = [request.role] if request.role else variants

    titles = distinct_titles(jobs)
    try:
        relevant_titles = classify_titles(titles, role_names[0], request.seniority)
    except LLMError as exc:
        # The filter must not end the run: fall back to keyword matching and say so in run notes.
        relevant_titles = {t for t in titles if stats.keyword_relevant(t, role_names)}
        update["errors"] = [f"Relevance filter fell back to keyword matching ({exc})."]

    # Code guarantees the obvious matches; the LLM decides the grey zone.
    relevant_titles |= {t for t in titles if stats.obvious_match(t, role_names, bool(request.seniority))}

    relevant = [job for job in jobs if job.title in relevant_titles]
    print(f"-> filter_relevance: {len(relevant)} of {len(jobs)} relevant ({len(titles)} distinct titles)")
    counts = {**state.get("counts", {}), "relevant": len(relevant)}
    return {**update, "jobs_relevant": relevant, "counts": counts}


def distinct_titles(jobs: list[Job]) -> list[str]:
    """Each title once, in first-seen order: many postings share a title, so this saves LLM calls."""
    seen: set[str] = set()
    titles: list[str] = []
    for job in jobs:
        if job.title not in seen:
            seen.add(job.title)
            titles.append(job.title)
    return titles


def classify_titles(titles: list[str], role: str, seniority: str | None) -> set[str]:
    """One LLM call per batch of numbered titles; returns the titles judged relevant."""
    relevant: set[str] = set()
    size = config.RELEVANCE_BATCH_SIZE
    for start in range(0, len(titles), size):
        batch = titles[start:start + size]
        numbered = "\n".join(f"{i}. {title}" for i, title in enumerate(batch, start=1))
        messages = [
            SystemMessage(RELEVANCE_SYSTEM),
            HumanMessage(RELEVANCE_USER.format(role=role, seniority=seniority or "any", titles=numbered)),
        ]
        result = get_gateway().call_structured(RelevanceResult, messages)
        relevant |= pick_titles(batch, result.relevant_ids)
    return relevant


def pick_titles(batch: list[str], ids: list[str]) -> set[str]:
    """Map the model's numbers back to titles, ignoring anything that is not a valid number."""
    picked: set[str] = set()
    for raw_id in ids:
        text = str(raw_id).strip().rstrip(".")
        if text.isdigit() and 1 <= int(text) <= len(batch):
            picked.add(batch[int(text) - 1])
    return picked
