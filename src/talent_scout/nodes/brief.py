"""`synthesize_brief`: the LLM writes wording; code assembles the final Brief (DESIGN.md 5.11).

The LLM only sees `brief_input()`, a compact JSON of computed numbers (never raw postings),
and returns a BriefDraft: sentences, metric refs, a title choice and the outlook reason.
Code then adds every number-bearing part and every decision: confidence, n_postings, evidence ids,
the outlook label (section 7.5), salary band,
skills and run notes (D15). The same JSON is later the allow-list for the number check.
"""

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout import config, stats
from talent_scout.llm import get_gateway
from talent_scout.models import (
    Brief,
    BriefDraft,
    EvidencePosting,
    HiringOutlook,
    Insight,
    Job,
    MarketStats,
    PostingSkills,
    Recommendations,
    SalaryBand,
    SkillCount,
)
from talent_scout.nodes.finalize import build_run_notes
from talent_scout.prompts import BRIEF_RETRY, BRIEF_SYSTEM, BRIEF_USER
from talent_scout.state import State


def synthesize_brief(state: State) -> dict:
    data = brief_input(state)
    messages = [
        SystemMessage(BRIEF_SYSTEM),
        HumanMessage(BRIEF_USER.format(role=data["role"], location=data["location"], data=json.dumps(data, indent=1))
                     + retry_note(state.get("validation_errors", []))),
    ]
    draft = get_gateway().call_structured(BriefDraft, messages)
    brief = assemble_brief(draft, state)
    attempt = state.get("attempts", 0) + 1
    print(f"-> synthesize_brief (attempt {attempt}): {len(draft.insights)} insights, outlook {brief.hiring_outlook.label}")
    return {"brief_draft": draft, "brief": brief, "attempts": attempt}


def retry_note(errors: list[str]) -> str:
    """On a retry, the validator's errors go back into the prompt (DESIGN.md 5.11)."""
    return BRIEF_RETRY.format(errors="\n".join(f"- {e}" for e in errors)) if errors else ""


# ---------- the numbers the LLM may use ----------


def skill_counts_for(state: State) -> list[SkillCount]:
    return stats.skill_counts(state.get("skill_findings", []), skills_analysed(state))


def skills_analysed(state: State) -> int:
    return state.get("counts", {}).get("skills_analysed", 0)


def pct(share: float | None) -> int | None:
    return None if share is None else round(share * 100)


def whole(value: float | None) -> int | None:
    """Money as a whole number: given 169050.0, the model would write "169050.0 USD"."""
    return None if value is None else round(value)


def outlook_for(state: State) -> tuple[dict[str, Any], str, list[str]]:
    """(signals, label, basis): the hiring outlook decided by code (section 7.5)."""
    signals = stats.outlook_signals(state["stats"], [c.share for c in skill_counts_for(state)],
                                    state["search_plan"].max_days_old)
    label, basis = stats.hiring_outlook(signals)
    return signals, label, basis


def brief_input(state: State) -> dict[str, Any]:
    """Compact JSON for the LLM. Percentages are pre-computed so the model never has to do arithmetic."""
    s: MarketStats = state["stats"]
    request, plan = state["request"], state["search_plan"]
    skills = skill_counts_for(state)
    signals, label, basis = outlook_for(state)
    return {
        "role": request.role,
        "location": request.location_text or plan.where or config.COUNTRY_NAMES.get(plan.country_code, ""),
        "country": config.COUNTRY_NAMES.get(plan.country_code, plan.country_code),
        "postings": {"found": s.n_found, "unique": s.n_unique, "relevant": s.n_relevant,
                     "analysed_for_skills": skills_analysed(state)},
        # The window lengths are values too, so "posted in the last 14 days" passes the number check.
        "recency": {"median_age_days": s.median_age_days, "recent_window_days": config.RECENT_DAYS,
                    "posted_last_14_days_pct": pct(s.share_posted_last_14d),
                    "long_open_days": config.LONG_OPEN_DAYS, "older_than_30_days_pct": pct(s.share_older_30d),
                    "postings_without_date": s.n_undated},
        "employers": {"count": s.n_employers, "top5": [{"name": n, "postings": c} for n, c in s.top_employers],
                      "top5_share_pct": pct(s.employer_concentration_top5)},
        "salary": {"currency": s.salary.currency, "period": "year", "n_disclosed": s.salary.n_disclosed,
                   "disclosed_pct": pct(s.salary.disclosure_share), "median": whole(s.salary.median),
                   # p25 to p75 is the middle 50%: the 50 is data too, so "the middle 50%" passes the number check
                   "middle_band_pct": 50,
                   "p25": whole(s.salary.p25), "p75": whole(s.salary.p75),
                   "predicted_excluded": s.salary.n_predicted_excluded, "outliers_dropped": s.salary.n_dropped_outliers,
                   "not_annual_excluded": s.salary.n_not_annual},
        "skills": [{"skill": c.skill, "postings": c.count, "share_pct": pct(c.share)} for c in skills],
        # Computed by code (budget.py); null when the user gave no budget.
        "budget": None if s.budget is None else {
            "as_written": s.budget.text, "yearly": whole(s.budget.yearly), "position": s.budget.position,
            "disclosed_salaries_lower_pct": pct(s.budget.share_below), "compared_with": s.budget.n_compared,
            "note": s.budget.note},
        "top_titles": [{"title": t, "postings": n} for t, n in s.top_titles],
        # Decided by code; the model only explains it. null older_than_30_days_pct = not measured.
        "outlook": {
            "label": label,
            "decided_by": basis,
            "signals": {
                "relevant_postings": signals["relevant_postings"], "adzuna_matching_ads": signals["market_total"],
                "posted_last_14_days_pct": pct(signals["posted_last_14d"]), "employers": signals["employers"],
                "top5_employer_share_pct": pct(signals["top5_employer_share"]),
                "older_than_30_days_pct": pct(signals["older_30d"]),
                "skills_in_over_40pct_of_postings": signals["strict_skills"],
            },
            "thresholds": {"high_demand_postings": config.HIGH_DEMAND_POSTINGS,
                           "very_high_demand_ads": config.VERY_HIGH_DEMAND_ADS,
                           "many_employers": config.MANY_EMPLOYERS},
        },
        "search": {"date_window_days": plan.max_days_old, "broadening_steps": state.get("broaden_log", [])},
        "assumptions": state.get("assumptions", []),
        "warnings": state.get("errors", []),
    }


# ---------- assembly (code) ----------


def assemble_brief(draft: BriefDraft, state: State) -> Brief:
    s: MarketStats = state["stats"]
    jobs = state.get("jobs_relevant", [])
    skills = skill_counts_for(state)
    n_skills = skills_analysed(state)

    insights = []
    for item in draft.insights:
        label, n = stats.confidence(item.metric_ref, s.n_relevant, s.salary.n_disclosed, n_skills)
        insights.append(Insight(statement=with_separators(item.statement.strip()), metric_ref=item.metric_ref, confidence=label,
                                n_postings=n, evidence_ids=evidence_ids(item.metric_ref, jobs, state.get("skill_findings", []), skills)))

    data = brief_input(state)
    _, label, basis = outlook_for(state)
    return Brief(
        status="ok",
        role=data["role"] or "",
        location=data["location"],
        summary=with_separators(draft.summary.strip()),
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.recommended_job_title.strip(),
            salary_band=salary_band(s),
            top_skills=stats.recommendable_skills(skills),
        ),
        hiring_outlook=HiringOutlook(label=label, reason=with_separators(draft.outlook_reason.strip()), basis=basis),
        stats=s,
        skill_counts=skills,
        evidence=evidence_postings(insights, jobs),
        run_notes=build_run_notes(state),
    )


_BARE_NUMBER = re.compile(r"(?<![\d.,])\d{5,}(?![\d.,])")


_PERCENT_WORD = re.compile(r"(\d)\s?(?:percent|per cent)\b", re.IGNORECASE)


def with_separators(text: str) -> str:
    """Consistent number style, done by code so it never depends on the model: plain numbers of
    10,000 or more get thousands separators ("169050" -> "169,050"; years are untouched), and
    "46 percent" becomes "46%" like every other percentage in the brief."""
    text = _PERCENT_WORD.sub(r"\1%", text)
    return _BARE_NUMBER.sub(lambda m: f"{int(m.group()):,}", text)


def evidence_postings(insights: list[Insight], jobs: list[Job]) -> list[EvidencePosting]:
    """Every posting cited by an insight, once, with its link (so the Markdown can show real ads)."""
    by_id = {j.id: j for j in jobs}
    cited = dict.fromkeys(i for insight in insights for i in insight.evidence_ids if i in by_id)
    return [EvidencePosting(id=i, title=by_id[i].title, company=by_id[i].company, url=by_id[i].url) for i in cited]


def salary_band(s: MarketStats) -> SalaryBand:
    n = s.salary.n_disclosed
    basis = (f"25th to 75th percentile of {n} disclosed salaries" if n
             else "No salary disclosed in these postings")
    return SalaryBand(low=s.salary.p25, high=s.salary.p75, currency=s.salary.currency, basis=basis)


def evidence_ids(metric_ref: str, jobs: list[Job], findings: list[PostingSkills], skills: list[SkillCount]) -> list[str]:
    """Up to 3 example postings behind an insight, so a reader can open real ads (D15)."""
    if metric_ref in ("salary", "pay_transparency"):
        chosen = [j for j in jobs if j.salary_is_predicted is not True and stats.has_salary(j)] or jobs
    elif metric_ref == "skills" and skills:
        return postings_mentioning(skills[0].skill, findings)[:3]
    elif metric_ref == "employers":
        top_employers, _ = stats.top_employers(jobs)
        top = stats.normalise_company(top_employers[0][0]) if top_employers else ""
        chosen = [j for j in jobs if top and stats.normalise_company(j.company) == top]
    elif metric_ref == "recency":
        chosen = sorted((j for j in jobs if j.created), key=lambda j: j.created, reverse=True)
    else:
        chosen = jobs
    return [j.id for j in chosen[:3]]


def postings_mentioning(skill: str, findings: list[PostingSkills]) -> list[str]:
    """Ids of postings whose extracted skills include `skill` (after alias merging)."""
    target = stats.skill_key(skill)
    ids: list[str] = []
    for finding in findings:
        for raw in finding.skills:
            name = stats.canonical_skill(raw)
            if name and stats.skill_key(name) == target:
                ids.append(finding.job_id)
                break
    return ids
