"""Skill analysis in parallel batches: `fan_out_batches` -> `analyze_batch` (x N) -> `merge_skills`.

Why Send: the assignment asks to split more than 200 postings into batches and merge the results.
`fan_out_batches` is a conditional edge that returns one `Send` per batch of 25, so LangGraph runs
the batches as parallel branches of the graph, each with only its own postings as input. Their
results meet in `merge_skills` through reducers on the state (`skill_findings` appends,
`batches_failed` and `skills_analysed` add up). A failed batch is retried once inside its branch,
then skipped and recorded, so one bad batch never stops the run (DESIGN.md 5.10).
"""

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from talent_scout import config, stats
from talent_scout.llm import LLMError, get_gateway
from talent_scout.models import BatchSkills, Job, PostingSkills
from talent_scout.prompts import SKILLS_SYSTEM, SKILLS_USER
from talent_scout.state import State

BATCH_ATTEMPTS = 2  # the first try plus one retry (DESIGN.md 5.10)


class BatchTask(TypedDict):
    """What one `analyze_batch` branch receives: its postings only, not the whole state."""

    batch: list[Job]
    number: int
    total: int


def fan_out_batches(state: State) -> list[Send] | str:
    """Conditional edge after compute_stats: one parallel branch per batch of 25 postings."""
    batches = split(postings_to_analyse(state), config.BATCH_SIZE)
    if not batches:
        return "merge_skills"  # nothing to analyse; merge_skills still records the counts
    print(f"-> fan_out_batches: {len(batches)} batch(es) of up to {config.BATCH_SIZE}, analysed in parallel")
    return [Send("analyze_batch", BatchTask(batch=batch, number=n, total=len(batches)))
            for n, batch in enumerate(batches, start=1)]


def analyze_batch(task: BatchTask) -> dict:
    """One branch: skills for one batch. Returns only additions, which the reducers merge."""
    batch = task["batch"]
    result = extract_with_retry(batch)
    if result is None:
        return {"batches_failed": 1,
                "errors": [f"Skill analysis batch {task['number']} of {task['total']} failed twice and was skipped "
                           f"({len(batch)} postings)."]}
    return {"skill_findings": result, "skills_analysed": len(batch)}


def merge_skills(state: State) -> dict:
    """Runs once, after every branch has finished: records the counts and reports the result."""
    relevant = state.get("jobs_relevant", [])
    jobs = postings_to_analyse(state)
    analysed = state.get("skills_analysed", 0)
    counts = stats.skill_counts(state.get("skill_findings", []), analysed)
    top = ", ".join(f"{c.skill} {c.count}" for c in counts[:5]) or "none"
    print(f"-> merge_skills: {state.get('batches_failed', 0)} batch(es) failed, {analysed} postings analysed; "
          f"top skills: {top}")
    update: dict = {"counts": {**state.get("counts", {}), "analysed": len(jobs), "skills_analysed": analysed}}
    if len(jobs) < len(relevant):
        update["errors"] = [f"Analysed a random sample of {len(jobs)} of {len(relevant)} relevant postings "
                            f"(fixed seed {config.SAMPLE_SEED})."]
    return update


def postings_to_analyse(state: State) -> list[Job]:
    # Seeded sample above MAX_POSTINGS_ANALYSED, so fan_out_batches and merge_skills see the same postings.
    return stats.sample_for_analysis(state.get("jobs_relevant", []))


def split(jobs: list[Job], size: int) -> list[list[Job]]:
    return [jobs[i:i + size] for i in range(0, len(jobs), size)]


def extract_with_retry(batch: list[Job]) -> list[PostingSkills] | None:
    """One LLM call per batch, retried once; None if both attempts fail."""
    for _ in range(BATCH_ATTEMPTS):
        try:
            return extract_skills(batch)
        except LLMError:
            continue
    return None


def extract_skills(batch: list[Job]) -> list[PostingSkills]:
    postings = "\n\n".join(f"id: {job.id} | title: {job.title}\ntext: {job.description}" for job in batch)
    messages = [SystemMessage(SKILLS_SYSTEM), HumanMessage(SKILLS_USER.format(postings=postings))]
    result = get_gateway().call_structured(BatchSkills, messages)
    return keep_batch_ids(result.postings, batch)


def keep_batch_ids(found: list[PostingSkills], batch: list[Job]) -> list[PostingSkills]:
    """Drop entries whose job_id is not in this batch (the model mistyped or invented one) and
    merge repeated ids. Postings the model left out simply count as 'no skills found'."""
    allowed = {job.id for job in batch}
    merged: dict[str, list[str]] = {}
    for entry in found:
        job_id = entry.job_id.strip()
        if job_id in allowed:
            merged.setdefault(job_id, []).extend(entry.skills)
    return [PostingSkills(job_id=job_id, skills=skills) for job_id, skills in merged.items()]
