"""`validate_brief`: code-only checks on the assembled brief (DESIGN.md 5.12).

All problems are collected (not just the first), because they are fed back to the LLM
on the next attempt. Pure helper functions, each unit-tested.
"""

import re
from typing import Any

from talent_scout import config
from talent_scout.models import Brief
from talent_scout.nodes.brief import brief_input
from talent_scout.state import State
from talent_scout.stats import normalise

MAX_REASON_WORDS = 30
LOW_SALARY_KEYWORDS = ("disclos", "rarely", "few postings", "not stated", "not shared")


def validate_brief(state: State) -> dict:
    brief: Brief = state["brief"]
    allowed = allowed_numbers(brief_input(state))
    widened = any("widened location" in step for step in state.get("broaden_log", []))
    country = config.COUNTRY_NAMES.get(state["search_plan"].country_code, "")
    errors = brief_errors(brief, allowed, widened_to=country if widened else None)
    status = "passed" if not errors else f"{len(errors)} problem(s): " + "; ".join(errors)[:300]
    print(f"-> validate_brief: {status}")
    return {"validation_errors": errors}


def brief_errors(brief: Brief, allowed: set[float], widened_to: str | None = None) -> list[str]:
    errors: list[str] = []
    s = brief.stats
    assert s is not None  # validate only runs for ok briefs

    # 2. Outlook: label is checked by the schema; the reason must be one short sentence.
    outlook = brief.hiring_outlook
    if outlook is None:
        errors.append("The hiring outlook is missing.")
    else:
        if sentence_count(outlook.reason) != 1:
            errors.append("The hiring outlook reason must be exactly one sentence.")
        if len(outlook.reason.split()) > MAX_REASON_WORDS:
            errors.append(f"The hiring outlook reason must be at most {MAX_REASON_WORDS} words.")
        if names_other_label(outlook.reason, outlook.label):
            errors.append(f"The outlook is '{outlook.label}' (decided by code); the reason must not suggest another label.")

    # 3. Summary length.
    if not 2 <= sentence_count(brief.summary) <= 3:
        errors.append(f"The summary must be 2 to 3 sentences (it has {sentence_count(brief.summary)}).")

    # 4. Insight count and coverage (volume, pay and skills are what a client asks about, section 1.1).
    if not 3 <= len(brief.insights) <= 8:
        errors.append(f"Write 3 to 8 insights (there are {len(brief.insights)}).")
    refs = {i.metric_ref for i in brief.insights}
    # A skills insight is required only when skills were found (nurse snippets, for example, often name none).
    needed_refs = ("volume", "salary", "skills") if brief.skill_counts else ("volume", "salary")
    for needed in needed_refs:
        if needed not in refs:
            errors.append(f"Add an insight with metric_ref '{needed}'.")

    # 5. Every statistic-looking number must come from the input data.
    texts = [("summary", brief.summary)] + [(f"insight {n}", i.statement) for n, i in enumerate(brief.insights, 1)]
    if outlook is not None:
        texts.append(("outlook reason", outlook.reason))
    for where, text in texts:
        for token, value in unknown_numbers(text, allowed):
            errors.append(f"The {where} uses '{token}', which is not in the data; use only numbers from the JSON.")

    # 6. Recommended title must be one of the observed titles.
    titles = {normalise(t) for t, _ in s.top_titles}
    if brief.recommendations and normalise(brief.recommendations.job_title) not in titles:
        errors.append("recommended_job_title must be copied exactly from top_titles.")

    # 7. Thin salary data must be called out, and stays Low confidence.
    if s.salary.n_disclosed < config.SALARY_MEDIUM_MIN:
        for insight in brief.insights:
            if insight.metric_ref == "salary":
                if not any(k in insight.statement.lower() for k in LOW_SALARY_KEYWORDS):
                    errors.append("Fewer than 10 salaries were disclosed: the salary insight must say pay is rarely disclosed.")
                if insight.confidence != "Low":
                    errors.append("The salary insight must have Low confidence.")

    # 7b. The pay finding must state the pay (assignment: "briefs are specific"). Live sample: the salary
    # insight said only "pay is rarely disclosed, with 6 salaries", and the median never appeared.
    salary_insights = [i.statement for i in brief.insights if i.metric_ref == "salary"]
    if s.salary.median is not None and salary_insights and not any(states_value(t, s.salary.median) for t in salary_insights):
        errors.append(f"The salary insight must state the median ({s.salary.median:,.0f} {s.salary.currency} a year) "
                      "and the middle 50%.")
    # 7c. With few salaries, "rarely disclosed" belongs in the salary insight; a second insight would repeat it.
    if s.salary.n_disclosed < config.SALARY_MEDIUM_MIN and {"salary", "pay_transparency"} <= {i.metric_ref for i in brief.insights}:
        errors.append("Fewer than 10 salaries were disclosed: say so in the salary insight and drop the "
                      "pay_transparency insight, which would repeat it.")

    # 8. A widened search changes the meaning of the brief, so the summary must say so (5.9).
    if widened_to and not mentions_widening(brief.summary, widened_to):
        errors.append(f"The search was widened to all of {widened_to}: say so in the summary.")
    return errors


# ---------- helpers ----------


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def names_other_label(reason: str, label: str) -> bool:
    """True if the reason argues for a label code did not pick. 'competitive' is left out on purpose:
    it is also an ordinary word ("standard pay is competitive" is part of the Favourable definition)."""
    text = reason.lower()
    return any(other.lower() in text for other in ("Favourable", "Hard to fill") if other != label)


def sentence_count(text: str) -> int:
    """Sentences are separated by . ! or ? followed by whitespace ('1.45 million' stays one sentence)."""
    return len([part for part in _SENTENCE_BREAK.split(text.strip()) if part])


def mentions_widening(summary: str, country: str) -> bool:
    """The summary says the search covered the whole country."""
    text = summary.lower()
    return country.lower() in text or any(w in text for w in ("widen", "nationwide", "country-wide", "countrywide"))


_NUMBER = re.compile(
    r"(?P<cur>[₹$£€])?\s?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s?(?P<unit>%|percent\b|lakhs?\b|lpa\b|crores?\b|cr\b|million\b|mn\b|m\b|k\b)?",
    re.IGNORECASE,
)
_MULTIPLIERS = {"lakh": 1e5, "lakhs": 1e5, "lpa": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7,
                "million": 1e6, "mn": 1e6, "m": 1e6, "k": 1e3}
_CURRENCY_AFTER = re.compile(r"^\s?(INR|USD|GBP|EUR|AUD|CAD|CHF|NZD|SGD|ZAR|BRL|MXN|PLN|rupees|dollars|pounds|euros)\b", re.I)


def states_value(text: str, value: float) -> bool:
    """True if the text contains `value`, written plainly or with a unit ('1,100,000', '11 lakh', '1.1 million')."""
    for match in _NUMBER.finditer(text):
        number = float(match["num"].replace(",", "")) * _MULTIPLIERS.get((match["unit"] or "").lower(), 1)
        if abs(number - value) <= 0.01 * value:
            return True
    return False


def unknown_numbers(text: str, allowed: set[float]) -> list[tuple[str, float]]:
    """Numbers that look like statistics but match nothing in `allowed`.

    Checked: any percentage, any currency amount, any other number of 10 or more.
    Ignored: small counts ("top 5"), and years 2000 to 2100.
    """
    unknown: list[tuple[str, float]] = []
    for match in _NUMBER.finditer(text):
        value = float(match["num"].replace(",", ""))
        unit = (match["unit"] or "").lower()
        is_pct = unit in ("%", "percent")
        is_money = bool(match["cur"]) or unit in _MULTIPLIERS or bool(_CURRENCY_AFTER.match(text[match.end():]))
        value *= _MULTIPLIERS.get(unit, 1)
        if not (is_pct or is_money) and (value < 10 or (value.is_integer() and 2000 <= value <= 2100)):
            continue
        if not matches_allowed(value, allowed):
            unknown.append((match.group(0).strip(), value))
    return unknown


def matches_allowed(value: float, allowed: set[float]) -> bool:
    """Equal within rounding: 0.5 absolute or 1% relative, so 67.7 matches 68 and 1.45 million matches 1,450,000."""
    return any(abs(value - a) <= max(0.5, 0.01 * abs(a)) for a in allowed)


def allowed_numbers(data: Any) -> set[float]:
    """Every number in the LLM's input JSON, including numbers inside strings (titles like 'Data Analyst L3',
    employers like '21K School', broadening steps like '30 to 60 days')."""
    found: set[float] = set()
    if isinstance(data, bool) or data is None:
        return found
    if isinstance(data, (int, float)):
        found.add(float(data))
    elif isinstance(data, str):
        for match in _NUMBER.finditer(data):
            value = float(match["num"].replace(",", ""))
            found.add(value * _MULTIPLIERS.get((match["unit"] or "").lower(), 1))
    elif isinstance(data, dict):
        for value in data.values():
            found |= allowed_numbers(value)
    elif isinstance(data, list):
        for value in data:
            found |= allowed_numbers(value)
    return found
