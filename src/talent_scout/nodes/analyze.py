"""`analyze_batches`: skills per posting, extracted by the LLM in batches of 25, merged by code.

Why a loop inside one node (D12): iterating over batches is not a routing decision, so it is
not a graph edge. Each batch is isolated by try/except: one bad batch is retried once, then
skipped and recorded, and the run continues. (Parallel batches with Send are out of scope.)
"""

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout import config, stats
from talent_scout.llm import LLMError, get_gateway
from talent_scout.models import BatchSkills, Job, PostingSkills
from talent_scout.prompts import SKILLS_SYSTEM, SKILLS_USER
from talent_scout.state import State

BATCH_ATTEMPTS = 2  # the first try plus one retry (DESIGN.md 5.10)


def analyze_batches(state: State) -> dict:
    relevant = state.get("jobs_relevant", [])
    jobs = stats.sample_for_analysis(relevant)
    errors: list[str] = []
    if len(jobs) < len(relevant):
        errors.append(f"Analysed a random sample of {len(jobs)} of {len(relevant)} relevant postings "
                      f"(fixed seed {config.SAMPLE_SEED}).")

    findings: list[PostingSkills] = []
    failed = 0
    analysed = 0
    batches = split(jobs, config.BATCH_SIZE)
    for number, batch in enumerate(batches, start=1):
        result = extract_with_retry(batch)
        if result is None:
            failed += 1
            errors.append(f"Skill analysis batch {number} of {len(batches)} failed twice and was skipped "
                          f"({len(batch)} postings).")
            continue
        findings.extend(result)
        analysed += len(batch)

    counts = stats.skill_counts(findings, analysed)
    top = ", ".join(f"{c.skill} {c.count}" for c in counts[:5]) or "none"
    print(f"-> analyze_batches: {len(batches)} batch(es), {failed} failed, {analysed} postings analysed; top skills: {top}")
    update: dict = {
        "skill_findings": findings,
        "batches_failed": failed,
        "counts": {**state.get("counts", {}), "analysed": len(jobs), "skills_analysed": analysed},
    }
    if errors:
        update["errors"] = errors
    return update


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
