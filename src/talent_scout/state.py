"""Graph state (DESIGN.md section 4.1).

How updates work: a node returns a dict with only the keys it changes. By default the new
value replaces the old one. Keys wrapped in `Annotated[..., reducer]` are merged instead:
`add` appends lists (so loops can add without losing earlier items) and `add_messages`
appends chat messages (and replaces a message with the same id).
`total=False` because the state fills up gradually as the graph runs.
"""

from operator import add
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from talent_scout.models import QA, Brief, BriefDraft, HiringRequest, Job, MarketStats, PostingSkills, SearchPlan


class State(TypedDict, total=False):
    # ---- input and intake ----
    # The user's original request, never changed, so intake can re-read it after each answer.
    raw_request: str
    # Latest parsed request; intake rebuilds it from raw_request + clarifications each round.
    request: HiringRequest
    # All questions asked and answers given. Appended (reducer) so earlier rounds are kept.
    clarifications: Annotated[list[QA], add]
    # Questions intake wants to ask now; read by ask_user and shown in the interrupt payload.
    pending_questions: list[str]
    # Clarification rounds done so far; route_after_intake stops asking at MAX_CLARIFY_ROUNDS.
    clarify_rounds: int
    # Intake's verdict: can we search? Forced true by code once rounds are exhausted.
    is_clear: bool
    # Defaults applied (e.g. "last 60 days"). Appended so every node can add its own; shown in run notes.
    assumptions: Annotated[list[str], add]

    # ---- search ----
    # What to search: title variants, where, country, date window, target count.
    search_plan: SearchPlan
    # Broadening steps taken; route_enough stops broadening at MAX_BROADEN_RETRIES.
    broaden_count: int
    # Current rung of the broaden ladder (0 none, 1 looser titles, 2 wider geography or no date limit).
    broaden_level: int
    # Human-readable line per broadening step, appended; goes to run notes and the summary.
    broaden_log: Annotated[list[str], add]
    # Fetch-loop conversation only: plan, model tool calls, short ToolMessage summaries.
    # add_messages appends; raw postings never go here (they live in jobs_raw).
    messages: Annotated[list[AnyMessage], add_messages]
    # Tool calls in the current fetch round; route_after_agent stops at MAX_TOOL_CALLS_PER_ROUND.
    # Reset by broaden_search so each round gets its own budget.
    tool_call_count: int

    # ---- data ----
    # Every posting fetched, across all rounds. Appended so broadening adds to earlier results;
    # duplicates are expected here and removed by dedupe.
    jobs_raw: Annotated[list[Job], add]
    # jobs_raw after dedupe (by id, then company/title/location). Recomputed each time, so replaced.
    jobs_unique: list[Job]
    # jobs_unique filtered to the requested role; all stats and "enough postings" use this.
    jobs_relevant: list[Job]
    # Funnel counts: found / unique / relevant / analysed, for run notes and the brief.
    counts: dict[str, int]
    # Adzuna's `count` (total matching ads) for the largest search before broadening: a market-size
    # signal for the hiring outlook that is not limited by how many pages we fetch. Kept as a max, so replaced.
    market_total: int

    # ---- analysis ----
    # Computed statistics (code only): demand, employers, recency, salary.
    stats: MarketStats
    # Per-posting skills extracted by the LLM; merged and counted by code. Appended (reducer):
    # the skill batches run as parallel branches (Send), and each branch adds its own findings.
    skill_findings: Annotated[list[PostingSkills], add]
    # Analysis batches skipped after a failed retry; shown in run notes. Summed (reducer): each branch adds 0 or 1.
    batches_failed: Annotated[int, add]
    # Postings in batches that succeeded (skills shares divide by this). Summed over the parallel branches.
    skills_analysed: Annotated[int, add]

    # ---- brief ----
    # Latest LLM draft (wording, metric refs, title, outlook); kept so a retry can see what failed.
    brief_draft: BriefDraft
    # Brief assembled by code from the draft plus stats; this is what validate_brief checks.
    brief: Brief
    # Problems found by validate_brief; fed back into the next synthesize_brief prompt.
    validation_errors: list[str]
    # Brief attempts so far; route_after_validate stops at MAX_BRIEF_ATTEMPTS.
    attempts: int

    # ---- outputs and diagnostics ----
    # Soft failures (API errors, failed batches). Appended from any node; shown in run notes.
    errors: Annotated[list[str], add]
    # The brief that was shipped (possibly with warnings), written to outputs/<thread_id>/brief.json.
    final_brief: Brief
    # final_brief rendered to Markdown by code (D16), written to brief.md.
    markdown: str
