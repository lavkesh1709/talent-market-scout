"""Pure functions: no LLM, no I/O, fully unit-tested.

Code computes every number in the brief (D15): dedupe, salary, demand, confidence and
outlook signals and skill merging live here.
"""

import random
import re
from collections import Counter
from datetime import datetime
from typing import Any

from talent_scout import config
from talent_scout.models import Job, MarketStats, OutlookLabel, PostingSkills, SalaryStats, SkillCount

_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")
# Legal suffixes that make the same employer look different ("Acme Ltd" vs "Acme").
_COMPANY_SUFFIXES = {
    "inc", "incorporated", "ltd", "limited", "llc", "llp", "plc", "corp", "corporation", "co",
    "company", "gmbh", "pvt", "private", "pte", "pty", "sa", "ag", "bv",
}


def normalise(text: str | None) -> str:
    """Lowercase, drop punctuation, collapse spaces."""
    return _SPACES.sub(" ", _PUNCT.sub(" ", (text or "").lower())).strip()


def normalise_company(name: str | None) -> str:
    words = [w for w in normalise(name).split() if w not in _COMPANY_SUFFIXES]
    return " ".join(words)


def dedupe_key(job: Job) -> tuple[str, str, str]:
    """Same company + title + location = same posting (D10). Different locations stay separate."""
    return normalise_company(job.company), normalise(job.title), normalise(job.location)


def dedupe(jobs: list[Job]) -> list[Job]:
    """Remove exact duplicates by id, then reposts by (company, title, location). Keeps the first seen."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[Job] = []
    for job in jobs:
        key = dedupe_key(job)
        if job.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(job.id)
        seen_keys.add(key)
        unique.append(job)
    return unique


# Words that only state a level; used to loosen titles (broaden) and to spot obvious matches.
SENIORITY_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "chief", "head", "entry", "level",
    "mid", "associate", "graduate", "trainee", "intern", "i", "ii", "iii", "iv",
}


def strip_seniority(title: str) -> str:
    return " ".join(w for w in normalise(title).split() if w not in SENIORITY_WORDS)


def obvious_match(title: str, names: list[str], seniority_requested: bool) -> bool:
    """A title that IS the role or a searched variant ("Sr. Data Analyst" for "data analyst").

    The LLM filter occasionally leaves out even these when listing numbers, so code always keeps them.
    If the user asked for a seniority, levels are not ignored (the variants already carry it).
    """
    if seniority_requested:
        return normalise(title) in {normalise(n) for n in names}
    return strip_seniority(title) in {strip_seniority(n) for n in names}


def keyword_relevant(title: str, title_variants: list[str]) -> bool:
    """Fallback relevance rule when the LLM filter fails: the posting title contains every
    word of at least one searched title variant (e.g. 'data analyst' matches 'Senior Data Analyst - SQL')."""
    title_words = set(normalise(title).split())
    for variant in title_variants:
        variant_words = set(normalise(variant).split())
        if variant_words and variant_words <= title_words:
            return True
    return False


# ---------- salary (section 7.1) ----------


def to_annual(value: float, period: str = "year") -> float:
    """Normalise a salary to a yearly figure (hourly x2080, daily x260, weekly x52, monthly x12)."""
    if period not in config.ANNUAL_MULTIPLIERS:
        raise ValueError(f"unknown salary period: {period}")
    return value * config.ANNUAL_MULTIPLIERS[period]


def salary_value(job: Job) -> float | None:
    """One number per posting: the midpoint of a range, else whichever bound is given."""
    if job.salary_min is not None and job.salary_max is not None:
        return (job.salary_min + job.salary_max) / 2
    return job.salary_min if job.salary_min is not None else job.salary_max


def has_salary(job: Job) -> bool:
    return job.salary_min is not None or job.salary_max is not None


def median(values: list[float]) -> float | None:
    return percentile(values, 50)


def percentile(values: list[float], pct: float) -> float | None:
    """Linear interpolation between closest ranks (the common 'inclusive' method). None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def remove_outliers(values: list[float]) -> tuple[list[float], int]:
    """Drop values below 0.2x or above 5x the median of the whole set; return (kept, dropped count)."""
    mid = median(values)
    if mid is None:
        return [], 0
    low, high = mid * config.OUTLIER_LOW_FACTOR, mid * config.OUTLIER_HIGH_FACTOR
    kept = [v for v in values if low <= v <= high]
    return kept, len(values) - len(kept)


def split_implausible(values: list[float], currency: str) -> tuple[list[float], int]:
    """Keep values that can be a full-time annual salary; return (kept, count below the floor).
    Unknown currencies have no floor."""
    floor = config.MIN_ANNUAL_SALARY.get(currency, 0)
    kept = [v for v in values if v >= floor]
    return kept, len(values) - len(kept)


def clean_salaries(jobs: list[Job], currency: str) -> tuple[list[float], int, int, int]:
    """(kept yearly salaries, outliers dropped, not-annual left out, predicted excluded).
    Real (employer-stated) figures only; Adzuna's predicted salaries are excluded and counted."""
    predicted = [j for j in jobs if j.salary_is_predicted is True and has_salary(j)]
    real = [j for j in jobs if j.salary_is_predicted is not True and has_salary(j)]
    values: list[float] = []
    for job in real:
        value = salary_value(job)
        if value is not None:
            values.append(to_annual(value))  # Adzuna figures are annual already: a no-op kept for clarity
    # Before outlier removal, so a cluster of hourly rates cannot become the median.
    values, not_annual = split_implausible(values, currency)
    kept, dropped = remove_outliers(values)
    return kept, dropped, not_annual, len(predicted)


def disclosed_salaries(jobs: list[Job], currency: str) -> list[float]:
    """The salaries behind every salary figure in the brief; the budget check compares with these too."""
    return clean_salaries(jobs, currency)[0]


def salary_stats(jobs: list[Job], currency: str) -> SalaryStats:
    kept, dropped, not_annual, n_predicted = clean_salaries(jobs, currency)
    return SalaryStats(
        currency=currency,
        median=_round(median(kept)),
        p25=_round(percentile(kept, 25)),
        p75=_round(percentile(kept, 75)),
        n_disclosed=len(kept),
        n_dropped_outliers=dropped,
        n_predicted_excluded=n_predicted,
        n_not_annual=not_annual,
        disclosure_share=share(len(kept), len(jobs)),
    )


# ---------- demand (section 7.2) ----------


def share(part: int, whole: int) -> float:
    """part / whole rounded to 3 decimals; 0 when there is nothing to divide."""
    return round(part / whole, 3) if whole else 0.0


def top_employers(jobs: list[Job]) -> tuple[list[tuple[str, int]], float]:
    """Top 5 employers by posting count, and their share of ALL relevant postings (flags agency-heavy data).
    Postings without a company are left out of the ranking but stay in the denominator."""
    names: dict[str, str] = {}  # normalised key -> first display name seen
    counts: Counter[str] = Counter()
    for job in jobs:
        key = normalise_company(job.company)
        if key:
            names.setdefault(key, (job.company or "").strip())
            counts[key] += 1
    top = [(names[key], n) for key, n in counts.most_common(config.TOP_EMPLOYERS_KEPT)]
    return top, share(sum(n for _, n in top), len(jobs))


def top_titles(jobs: list[Job]) -> list[tuple[str, int]]:
    """Most common titles, grouping case and punctuation variants under the first form seen."""
    names: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for job in jobs:
        key = normalise(job.title)
        names.setdefault(key, job.title.strip())
        counts[key] += 1
    return [(names[key], n) for key, n in counts.most_common(config.TOP_TITLES_KEPT)]


def posting_ages(jobs: list[Job], now: datetime) -> tuple[list[float], int]:
    """Age in days of every dated posting (clamped at 0: a few carry slightly future timestamps),
    and how many postings had no usable date."""
    ages = [max(0.0, (now - job.created).total_seconds() / 86400) for job in jobs if job.created is not None]
    return ages, len(jobs) - len(ages)


def count_employers(jobs: list[Job]) -> int:
    """How many different employers (case and punctuation variants merged) posted these jobs."""
    return len({key for key in (normalise_company(job.company) for job in jobs) if key})


def market_stats(jobs: list[Job], counts: dict[str, int], currency: str, now: datetime,
                 market_total: int | None = None) -> MarketStats:
    """All demand and salary statistics for the relevant postings."""
    employers, concentration = top_employers(jobs)
    ages, undated = posting_ages(jobs, now)
    return MarketStats(
        n_found=counts.get("found", len(jobs)),
        n_unique=counts.get("unique", len(jobs)),
        n_relevant=len(jobs),
        top_employers=employers,
        employer_concentration_top5=concentration,
        median_age_days=_round(median(ages), 1),
        share_posted_last_14d=share(sum(a <= config.RECENT_DAYS for a in ages), len(ages)) if ages else None,
        share_older_30d=share(sum(a > config.LONG_OPEN_DAYS for a in ages), len(ages)) if ages else None,
        n_undated=undated,
        n_employers=count_employers(jobs),
        market_total=market_total,
        top_titles=top_titles(jobs),
        salary=salary_stats(jobs, currency),
    )


# ---------- confidence (section 7.4; assigned by code, never by the LLM) ----------


def level(n: int, high_min: int, medium_min: int) -> str:
    if n >= high_min:
        return "High"
    if n >= medium_min:
        return "Medium"
    return "Low"


def confidence(metric_ref: str, n_relevant: int, n_disclosed: int, n_skills_analysed: int) -> tuple[str, int]:
    """(confidence label, n postings behind it) for one insight type."""
    if metric_ref == "salary":
        return level(n_disclosed, config.SALARY_HIGH_MIN, config.SALARY_MEDIUM_MIN), n_disclosed
    if metric_ref == "skills":
        # Never High: descriptions are 500-character snippets, so skills are under-counted (D11).
        label = "Medium" if n_skills_analysed >= config.SKILLS_MEDIUM_MIN else "Low"
        return label, n_skills_analysed
    return level(n_relevant, config.GENERAL_HIGH_MIN, config.GENERAL_MEDIUM_MIN), n_relevant


# ---------- hiring outlook (section 7.5; decided by code, demand side only) ----------


def outlook_signals(stats: MarketStats, skill_shares: list[float], window_days: int | None) -> dict[str, Any]:
    """The measurable signals behind the outlook. There is no candidate-supply or pay-benchmark data,
    so every signal is about demand. `older_30d` is None when the search window was 30 days or less:
    such a search cannot contain older postings, so 0% would be an artefact, not a finding."""
    can_see_long_open = window_days is None or window_days > config.LONG_OPEN_DAYS
    return {
        "relevant_postings": stats.n_relevant,
        "market_total": stats.market_total,
        "posted_last_14d": stats.share_posted_last_14d,
        "employers": stats.n_employers,
        "top5_employer_share": stats.employer_concentration_top5,
        "older_30d": stats.share_older_30d if can_see_long_open else None,
        "strict_skills": sum(s > config.STRICT_SKILL_SHARE for s in skill_shares),
        # The user's budget against disclosed pay: the only pay-competitiveness signal we can measure.
        "budget_position": stats.budget.position if stats.budget else "not compared",
        "budget_yearly": stats.budget.yearly if stats.budget else None,
        "budget_n": stats.budget.n_compared if stats.budget else 0,
    }


def hiring_outlook(sig: dict[str, Any]) -> tuple[OutlookLabel, list[str]]:
    """Pick the outlook label from the signals, and say which signals decided it.

    Each test maps one phrase of the client's definitions to data:
    - Hard to fill ("scarce talent or high demand; long time-to-hire or premium pay"): at least 2 of
      roles staying open, a demanding skill profile, very high demand, a budget below most disclosed pay.
    - Favourable ("plenty of talent relative to demand; standard pay is competitive"): no demand signal,
      and no budget below the median.
    - Competitive ("many employers chasing the same profile"): everything else, including mixed signals.
    """
    n, total, fresh, older = sig["relevant_postings"], sig["market_total"], sig["posted_last_14d"], sig["older_30d"]
    high_demand = n >= config.HIGH_DEMAND_POSTINGS
    very_high_demand = total is not None and total >= config.VERY_HIGH_DEMAND_ADS
    # Freshness only means demand when there are enough postings to speak of (3 new ads are not a trend).
    fresh_demand = n >= config.MIN_RELEVANT_POSTINGS and fresh is not None and fresh >= config.FRESH_DEMAND_SHARE
    many_employers = sig["employers"] >= config.MANY_EMPLOYERS and sig["top5_employer_share"] <= config.SPREAD_TOP5_SHARE
    long_open = older is not None and older >= config.LONG_OPEN_SHARE
    strict = sig["strict_skills"] >= config.STRICT_SKILLS_MIN
    # Budget signals count only with enough salaries to compare (the Medium salary-confidence bar).
    pay_known = sig.get("budget_n", 0) >= config.SALARY_MEDIUM_MIN
    position = sig.get("budget_position", "not compared")
    budget_low = pay_known and position == "below the middle 50%"  # "premium pay" would be needed
    budget_under_median = pay_known and position in ("below the middle 50%", "lower half")

    fired = [text for on, text in [
        (high_demand, f"{n} relevant postings (high demand: {config.HIGH_DEMAND_POSTINGS} or more)"),
        (very_high_demand, f"Adzuna lists {total:,} matching ads (very high demand: {config.VERY_HIGH_DEMAND_ADS:,} or more)"
         if total is not None else ""),
        (fresh_demand, f"{_pct(fresh)}% posted in the last {config.RECENT_DAYS} days (current demand)"),
        (many_employers, f"{sig['employers']} employers, the top 5 hold {_pct(sig['top5_employer_share'])}% "
                         "(many employers chasing the same profile)"),
        (long_open, f"{_pct(older)}% open longer than {config.LONG_OPEN_DAYS} days (long time-to-hire)"),
        (strict, f"{sig['strict_skills']} skills each asked for in over 40% of postings (demanding profile)"),
        (budget_low, f"the budget is below the middle 50% of {sig.get('budget_n', 0)} disclosed salaries "
                     "(premium pay needed)"),
    ] if on]

    if long_open + strict + very_high_demand + budget_low >= 2:
        label: OutlookLabel = "Hard to fill"
    elif (not (high_demand or very_high_demand or fresh_demand or many_employers or long_open)
          and sig["strict_skills"] <= 1 and not budget_under_median):
        label = "Favourable"
        fired = [f"only {n} relevant postings, {sig['employers']} employers and no other demand signal"]
    else:
        label = "Competitive"
    if older is None:
        fired.append(f"time-to-hire not measured: the search covered only the last {config.LONG_OPEN_DAYS} days or less")
    return label, fired


def _pct(share: float | None) -> int:
    return round((share or 0) * 100)


def _round(value: float | None, digits: int = 0) -> float | None:
    """Salaries to whole units, ages to one decimal: brief numbers stay readable and checkable."""
    return None if value is None else round(value, digits)


# ---------- skills (section 7.3) ----------

# Spelling variants -> one canonical name, so "postgres" and "PostgreSQL" count as one skill.
# Keys are lowercase with single spaces (see skill_key).
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "java script": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI", "ms power bi": "Power BI",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "sql": "SQL", "mssql": "SQL Server", "ms sql": "SQL Server", "sql server": "SQL Server",
    "python": "Python", "python3": "Python", "python 3": "Python",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    # Seen in a live "Data Scientist, London" run: "AI" and "Artificial Intelligence" were counted apart.
    "ai": "Artificial Intelligence", "artificial intelligence": "Artificial Intelligence",
    "nlp": "Natural Language Processing", "natural language processing": "Natural Language Processing",
    "genai": "Generative AI", "gen ai": "Generative AI", "generative ai": "Generative AI",
    "llm": "Large Language Models", "llms": "Large Language Models",
    "large language model": "Large Language Models", "large language models": "Large Language Models",
    "golang": "Go", "go": "Go",
    "c#": "C#", "csharp": "C#", ".net": ".NET", "dotnet": ".NET",
    "net": ".NET", "net core": ".NET Core", ".net core": ".NET Core",  # the model sometimes drops the dot
    "ci/cd": "CI/CD", "cicd": "CI/CD",
    "tableau": "Tableau", "r": "R", "sas": "SAS", "spark": "Spark", "apache spark": "Spark", "pyspark": "PySpark",
}

# The prompt already says "no soft skills"; code removes the ones that slip through.
SOFT_SKILLS = {
    "communication", "communication skills", "teamwork", "team player", "problem solving", "problem-solving",
    "leadership", "attention to detail", "analytical skills", "analytical thinking", "stakeholder management",
    "time management", "collaboration", "interpersonal skills", "critical thinking", "presentation skills",
}


def skill_key(name: str) -> str:
    """Lowercase, single spaces, no trailing punctuation. Keeps inner symbols: 'C++', 'C#', 'Node.js' stay distinct."""
    return _SPACES.sub(" ", name.lower()).strip().strip(".,;:")


def canonical_skill(name: str) -> str | None:
    """Canonical display name, or None for empty strings and soft skills."""
    key = skill_key(name)
    if not key or key in SOFT_SKILLS:
        return None
    return SKILL_ALIASES.get(key, name.strip().strip(".,;:"))


def skill_counts(findings: list[PostingSkills], n_analysed: int) -> list[SkillCount]:
    """Count each skill ONCE per posting (a set per posting), merge variants, keep the top 15.

    share = postings mentioning the skill / postings analysed.
    """
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}  # key -> first canonical spelling seen
    for finding in findings:
        keys_in_posting: set[str] = set()
        for raw in finding.skills:
            name = canonical_skill(raw)
            if name is None:
                continue
            key = skill_key(name)
            display.setdefault(key, name)
            keys_in_posting.add(key)
        counts.update(keys_in_posting)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], display[item[0]].lower()))
    return [SkillCount(skill=display[key], count=n, share=share(n, n_analysed))
            for key, n in ranked[:config.TOP_SKILLS_KEPT]]


def recommendable_skills(counts: list[SkillCount]) -> list[str]:
    """Skills for the recommendations: the most frequent 5 of those seen in at least 2 postings (section 7.3)."""
    eligible = [c.skill for c in counts if c.count >= config.MIN_POSTINGS_FOR_SKILL_RECOMMENDATION]
    return eligible[:config.MAX_RECOMMENDED_SKILLS]


def sample_for_analysis(jobs: list[Job]) -> list[Job]:
    """Above MAX_POSTINGS_ANALYSED, a random sample with a fixed seed (same input -> same sample), in original order."""
    if len(jobs) <= config.MAX_POSTINGS_ANALYSED:
        return jobs
    rng = random.Random(config.SAMPLE_SEED)
    chosen = set(rng.sample(range(len(jobs)), config.MAX_POSTINGS_ANALYSED))
    return [job for i, job in enumerate(jobs) if i in chosen]
