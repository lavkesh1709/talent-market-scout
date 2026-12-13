"""Pure functions: no LLM, no I/O, fully unit-tested.

M5 adds dedupe and the keyword relevance fallback. Salary, demand, skills and confidence
rules (DESIGN.md section 7) are added in M6 and M7.
"""

import re

from talent_scout.models import Job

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
