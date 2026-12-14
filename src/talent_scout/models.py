"""Pydantic models (DESIGN.md section 4.2).

Two kinds of models live here:
- LLM outputs (IntakeResult, SearchPlan, PostingSkills, BriefDraft). Every field has a
  description because the description is sent to the model as part of the schema.
  Size rules ("1 to 3 questions", "2 to 5 titles") are stated in descriptions and enforced
  by code in the nodes, not by hard validators: a strict validator would turn a small model
  slip into a failed call instead of something the node can trim or the retry loop can fix.
- Code-built models (stats, Brief, RunNotes). The LLM never fills these numbers (D15).
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

MetricRef = Literal["volume", "recency", "employers", "salary", "skills", "pay_transparency"]
Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
BudgetPosition = Literal["below the middle 50%", "lower half", "upper half", "above the middle 50%", "not compared"]


# ---------- intake and clarification ----------


class QA(BaseModel):
    """One clarifying question and the user's answer, kept for run notes and for re-running intake."""

    question: str = Field(description="Question the agent asked")
    answer: str = Field(description="User's answer exactly as typed; may be empty or vague")


class HiringRequest(BaseModel):
    """What the user wants to hire for, as far as it is known. Fields stay null when not given."""

    role: str | None = Field(default=None, description="Normalised job title, e.g. 'Data Analyst'. Null if not given")
    role_family_clear: bool = Field(
        default=False,
        description="True only if the role maps to one job family (e.g. 'Data Analyst'); "
        "false for bare words like 'Engineer', 'Developer', 'Manager', 'Analyst', 'Consultant'",
    )
    location_text: str | None = Field(
        default=None, description="Location name, normalised and capitalised, e.g. 'Bangalore' for 'blr', 'London'"
    )
    location_scope: Literal["city", "region", "country", "remote", "unknown"] = Field(
        default="unknown", description="How wide the location is"
    )
    country_code: str | None = Field(
        default=None, description="Two-letter lowercase Adzuna country code, e.g. 'in', 'us', 'gb'. Null if unknown"
    )
    seniority: str | None = Field(default=None, description="e.g. 'junior', 'senior', 'lead'. Null if not stated")
    budget_text: str | None = Field(
        default=None,
        description="The pay budget, CTC or salary offer the user stated, copied exactly as written "
        "(e.g. '12 LPA', '£45k', '$120,000 a year'). Null if none. Code reads the amount, not the model",
    )
    work_mode: Literal["remote", "onsite", "hybrid", "any"] | None = Field(
        default=None, description="Work mode if stated, else null"
    )
    currency: str | None = Field(
        default=None, description="Currency the user asked for (ISO code like 'USD'), only if they asked"
    )


class IntakeResult(BaseModel):
    """LLM output of the `intake` node."""

    request: HiringRequest = Field(description="Everything understood so far from the request and the answers")
    is_clear: bool = Field(description="True if role and location are clear enough to search")
    questions: list[str] = Field(
        default_factory=list,
        description="0 to 3 specific questions, only about things that change the search, with examples. "
        "Empty when is_clear is true",
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Defaults applied, each as a short sentence, e.g. 'Searched the last 60 days'"
    )


# ---------- search ----------


class SearchPlan(BaseModel):
    """LLM output of `plan_search`: what the fetch agent should search for."""

    title_variants: list[str] = Field(
        description="2 to 5 job titles to search, the main title first, e.g. ['data analyst', 'business data analyst']"
    )
    where: str = Field(description="Location for Adzuna's 'where' parameter; empty string for the whole country")
    country_code: str = Field(description="Two-letter lowercase Adzuna country code")
    max_days_old: int | None = Field(default=60, description="Only postings from the last N days; null for no limit")
    target_postings: int = Field(default=100, description="How many postings to aim for in total")


class Job(BaseModel):
    """One job posting, normalised from an Adzuna search result (see docs/adzuna_notes.md)."""

    id: str = Field(description="Adzuna posting id")
    title: str = Field(description="Job title as posted")
    company: str | None = Field(default=None, description="Employer name, if given")
    location: str | None = Field(default=None, description="Location display name, if given")
    description: str = Field(default="", description="Posting text; Adzuna returns a snippet of at most 500 characters")
    created: datetime | None = Field(default=None, description="When the posting was created (UTC), if parseable")
    salary_min: float | None = Field(default=None, description="Lower salary bound as given by Adzuna (annual)")
    salary_max: float | None = Field(default=None, description="Upper salary bound as given by Adzuna (annual)")
    salary_is_predicted: bool | None = Field(
        default=None, description="True if Adzuna estimated the salary instead of the employer stating it"
    )
    contract_type: str | None = Field(default=None, description="e.g. 'permanent' or 'contract', if given")
    url: str | None = Field(default=None, description="Link to the posting on Adzuna (query string removed)")


# ---------- statistics (computed by code) ----------


class SalaryStats(BaseModel):
    currency: str = Field(description="Currency of the search country, e.g. 'INR'. Never converted (D13)")
    period: Literal["year"] = Field(default="year", description="All salaries are normalised to annual")
    median: float | None = Field(default=None, description="Median annual salary; null if none disclosed")
    p25: float | None = Field(default=None, description="25th percentile; null if none disclosed")
    p75: float | None = Field(default=None, description="75th percentile; null if none disclosed")
    n_disclosed: int = Field(description="Real (non-predicted) salaries kept after outlier removal")
    n_dropped_outliers: int = Field(default=0, description="Salaries dropped as below 0.2x or above 5x the median")
    n_predicted_excluded: int = Field(default=0, description="Postings skipped because Adzuna predicted the salary")
    n_not_annual: int = Field(
        default=0, description="Real salaries below the currency's annual floor (likely hourly/daily/monthly), left out"
    )
    disclosure_share: float = Field(description="n_disclosed / postings analysed, 0 to 1")


class BudgetCheck(BaseModel):
    """The user's stated budget compared with the disclosed salaries. Computed by code (budget.py)."""

    text: str = Field(description="The budget as the user wrote it, e.g. '12 LPA'")
    yearly: float | None = Field(default=None, description="The budget as a yearly amount in `currency`; null if unreadable")
    currency: str = Field(description="Currency of the search country")
    n_compared: int = Field(default=0, description="Disclosed salaries it was compared with")
    share_below: float | None = Field(default=None, description="Share of those salaries below the budget, 0 to 1")
    position: BudgetPosition = Field(default="not compared", description="Where the budget sits among those salaries")
    note: str = Field(default="", description="Why it was not compared, or a caveat")


class MarketStats(BaseModel):
    n_found: int = Field(description="Postings returned by Adzuna, before dedupe")
    n_unique: int = Field(description="Postings left after dedupe")
    n_relevant: int = Field(description="Postings judged relevant to the role")
    top_employers: list[tuple[str, int]] = Field(description="Up to 5 (employer, posting count), most first")
    employer_concentration_top5: float = Field(description="Share of relevant postings from the top 5 employers, 0 to 1")
    median_age_days: float | None = Field(description="Median posting age in days; null if no dates")
    share_posted_last_14d: float | None = Field(description="Share of dated postings from the last 14 days, 0 to 1")
    # The next two are needed by section 7.2 ("postings without a date are ... counted") and 7.5 (outlook signal).
    share_older_30d: float | None = Field(
        default=None, description="Share of dated postings older than 30 days, 0 to 1 (long-open roles)"
    )
    n_undated: int = Field(default=0, description="Relevant postings without a usable date, excluded from recency stats")
    # Outlook signals (section 7.5): how many employers compete, and the market size Adzuna reports.
    n_employers: int = Field(default=0, description="Different employers among the relevant postings")
    market_total: int | None = Field(
        default=None, description="Adzuna's `count` (matching ads) for the largest search before any broadening"
    )
    budget: BudgetCheck | None = Field(default=None, description="The user's budget against disclosed salaries, if given")
    top_titles: list[tuple[str, int]] = Field(description="Most common posting titles with counts, most first")
    salary: SalaryStats = Field(description="Salary statistics")


class PostingSkills(BaseModel):
    """LLM output per posting in `analyze_batch`."""

    job_id: str = Field(description="The id of the posting, copied exactly from the input")
    skills: list[str] = Field(
        default_factory=list,
        description="Hard skills, tools and technologies written in the text, e.g. 'SQL', 'Power BI'. "
        "No soft skills, nothing inferred. Empty if none",
    )


class BatchSkills(BaseModel):
    """LLM output of `analyze_batch` for one batch (structured output needs one object, not a bare list)."""

    postings: list[PostingSkills] = Field(
        default_factory=list, description="One entry per posting in the batch, in the same order"
    )


class RelevanceResult(BaseModel):
    """LLM output of `filter_relevance` for one batch of numbered titles."""

    relevant_ids: list[str] = Field(
        default_factory=list,
        description="Numbers of the titles that are the requested role (same job family, seniority respected). "
        "Copy the numbers exactly; leave out everything else",
    )


class SkillCount(BaseModel):
    skill: str = Field(description="Canonical skill name")
    count: int = Field(description="Number of postings mentioning it (once per posting)")
    share: float = Field(description="count / postings analysed, 0 to 1")


# ---------- brief ----------


class InsightDraft(BaseModel):
    """What the LLM writes for one insight. Confidence and evidence are added by code."""

    statement: str = Field(description="One sentence using only numbers from the input JSON")
    metric_ref: MetricRef = Field(description="Which statistic the sentence is about")


class Insight(BaseModel):
    statement: str = Field(description="The insight sentence")
    metric_ref: MetricRef = Field(description="Which statistic the sentence is about")
    confidence: Confidence = Field(description="Assigned by code from the posting count (section 7.4)")
    n_postings: int = Field(description="Postings behind this insight; assigned by code")
    evidence_ids: list[str] = Field(
        default_factory=list, max_length=3, description="Up to 3 posting ids as examples; assigned by code"
    )


class EvidencePosting(BaseModel):
    """A real posting behind an insight, so a reader can open the ad (assignment: numbers trace to postings)."""

    id: str = Field(description="Adzuna posting id, as in Insight.evidence_ids")
    title: str = Field(description="Posting title")
    company: str | None = Field(default=None, description="Employer, if given")
    url: str | None = Field(default=None, description="Link to the posting on Adzuna")


class HiringOutlook(BaseModel):
    label: OutlookLabel = Field(description="Exactly one outlook label; decided by code from the signals (section 7.5)")
    reason: str = Field(
        description="One sentence, at most 30 words, citing at least one signal and saying it is based on posting data only"
    )
    basis: list[str] = Field(default_factory=list, description="The signals that decided the label; written by code")


class SalaryBand(BaseModel):
    low: float | None = Field(description="25th percentile, or null if no salaries disclosed")
    high: float | None = Field(description="75th percentile, or null if no salaries disclosed")
    currency: str = Field(description="Currency of the search country")
    period: Literal["year"] = Field(default="year", description="Always annual")
    basis: str = Field(description="How the band was computed, e.g. '25th to 75th percentile of 34 disclosed salaries'")


class Recommendations(BaseModel):
    job_title: str = Field(description="Title to advertise, chosen from top_titles")
    salary_band: SalaryBand = Field(description="Computed by code from salary stats")
    top_skills: list[str] = Field(description="From skill counts by code; each in at least 2 postings")


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list, description="Clarifying questions and answers")
    assumptions: list[str] = Field(default_factory=list, description="Defaults applied")
    postings_found: int = Field(default=0, description="Raw postings fetched")
    postings_after_dedupe: int = Field(default=0, description="Postings after dedupe")
    postings_relevant: int = Field(default=0, description="Postings judged relevant")
    postings_analysed: int = Field(default=0, description="Postings used for analysis (after any sampling)")
    broaden_steps: list[str] = Field(default_factory=list, description="Each broadening step taken")
    batches_failed: int = Field(default=0, description="Analysis batches skipped after a failed retry")
    llm_calls: int = Field(default=0, description="LLM calls used in this run (section 2.1)")
    adzuna_calls: int = Field(default=0, description="Live Adzuna calls used in this run (section 6.3)")
    warnings: list[str] = Field(default_factory=list, description="Soft failures and caveats")


class BriefDraft(BaseModel):
    """LLM output of `synthesize_brief`: wording and choices only, no computed numbers."""

    summary: str = Field(description="2 to 3 sentences for a client, using only numbers from the input JSON")
    insights: list[InsightDraft] = Field(description="3 to 8 insights")
    recommended_job_title: str = Field(description="One title copied exactly from top_titles")
    outlook_reason: str = Field(
        description="One sentence, at most 30 words, explaining why the market gets outlook.label (already decided "
        "by code): cite at least one value from outlook.signals and say it is based on posting data only"
    )


class Brief(BaseModel):
    """Final brief, assembled by code from BriefDraft plus computed stats."""

    status: Literal["ok", "insufficient_data"] = Field(description="'insufficient_data' when no relevant postings (D8)")
    role: str = Field(description="Role searched")
    location: str = Field(description="Location searched")
    summary: str = Field(description="Client-facing summary")
    insights: list[Insight] = Field(default_factory=list, description="Insights with code-assigned confidence")
    recommendations: Recommendations | None = Field(default=None, description="Null when status is insufficient_data")
    hiring_outlook: HiringOutlook | None = Field(default=None, description="Null only when status is insufficient_data")
    stats: MarketStats | None = Field(default=None, description="Computed statistics; null when there were no postings")
    # Agreed addition: lets a reader trace every skill figure in the text (e.g. "SQL in 4 of 49 postings").
    skill_counts: list[SkillCount] = Field(
        default_factory=list, description="Top skills with posting counts and shares; computed by code"
    )
    # Agreed addition: the postings named in Insight.evidence_ids, with links, so every insight can be checked.
    evidence: list[EvidencePosting] = Field(default_factory=list, description="Postings cited as evidence; by code")
    run_notes: RunNotes = Field(description="How the brief was produced")

    @model_validator(mode="after")
    def _outlook_matches_status(self) -> "Brief":
        # D8: an ok brief has exactly one outlook; a no-data brief must not invent one.
        if self.status == "ok" and self.hiring_outlook is None:
            raise ValueError("an 'ok' brief needs a hiring outlook")
        if self.status == "insufficient_data" and (self.hiring_outlook or self.recommendations):
            raise ValueError("an 'insufficient_data' brief has no outlook or recommendations")
        return self
