"""Budget check: the pay the user stated ("12 LPA", "£45k", "$120,000 a year") compared with the
salaries that employers disclosed in the relevant postings.

Both steps are code, never the LLM: intake only copies the user's words into `budget_text`.
Reading the budget is deliberately strict. Anything we cannot read with confidence (an unknown
currency, a bare "12" that cannot be a yearly salary) is reported as "not compared" with the reason,
never guessed. Different currencies are never converted (D13).
"""

import re

from talent_scout import config
from talent_scout.models import BudgetCheck, BudgetPosition
from talent_scout.stats import percentile, share

# Words for amounts. Lakh and crore are the Indian units (1 lakh = 100,000; 1 crore = 10,000,000).
UNITS = {
    "k": 1_000, "thousand": 1_000,
    "m": 1_000_000, "mn": 1_000_000, "million": 1_000_000,
    "l": 100_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "lpa": 100_000,
    "cr": 10_000_000, "crore": 10_000_000, "crores": 10_000_000,
}
INDIAN_UNITS = {"l", "lakh", "lakhs", "lac", "lacs", "lpa", "cr", "crore", "crores"}

# Pay periods, turned into a yearly amount with the same multipliers as salaries (section 7.1).
PERIODS = [
    (r"\b(per|an|a|/)\s*(hour|hr)\b|\bhourly\b|/h\b", "hour"),
    (r"\b(per|a|/)\s*day\b|\bdaily\b", "day"),
    (r"\b(per|a|/)\s*week\b|\bweekly\b", "week"),
    (r"\b(per|a|/)\s*(month|mo)\b|\bmonthly\b|\bpm\b", "month"),
]

# Explicit currency marks. "$" alone only says "some dollar": it matches any dollar currency.
CURRENCY_MARKS = [("us$", "USD"), ("usd", "USD"), ("£", "GBP"), ("gbp", "GBP"), ("€", "EUR"), ("eur", "EUR"),
                  ("₹", "INR"), ("inr", "INR"), ("rs", "INR"), ("sgd", "SGD"), ("aud", "AUD"), ("cad", "CAD")]
DOLLAR_CURRENCIES = {"USD", "AUD", "CAD", "SGD", "NZD", "MXN"}

_AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")?\b")


def stated_currency(text: str) -> str | None:
    """The currency the text names, if any; '$' for a bare dollar sign."""
    lowered = text.lower()
    for mark, code in CURRENCY_MARKS:
        if mark.isalpha():
            if re.search(rf"\b{re.escape(mark)}\b", lowered):
                return code
        elif mark in lowered:
            return code
    if any(unit in re.findall(r"[a-z]+", lowered) for unit in INDIAN_UNITS):
        return "INR"  # lakh and crore are only used for rupees
    return "$" if "$" in text else None


def read_budget(text: str, currency: str) -> tuple[float | None, str]:
    """(yearly amount in `currency`, note). The amount is None when the text cannot be read with confidence.

    Examples, for currency INR: "12 LPA" -> 1,200,000; "10-12 lakh" -> 1,100,000 (midpoint);
    "1.2 cr" -> 12,000,000; "1,00,000 per month" -> 1,200,000.
    """
    named = stated_currency(text)
    if named == "$" and currency not in DOLLAR_CURRENCIES:
        return None, f"the budget is in dollars but salaries here are in {currency}; no conversion is applied"
    if named not in (None, "$", currency):
        return None, f"the budget is in {named} but salaries here are in {currency}; no conversion is applied"

    cleaned = text.lower().replace(",", "")
    amounts = [(float(number), unit) for number, unit in _AMOUNT.findall(cleaned)]
    if not amounts:
        return None, "no amount found in the budget"
    # A range ("10-12 LPA", "40k to 50k"): the unit written once applies to both ends; use the midpoint.
    shared_unit = next((unit for _, unit in reversed(amounts) if unit), "")
    values = [number * UNITS.get(unit or shared_unit, 1) for number, unit in amounts[:2]]
    amount = sum(values) / len(values)

    period = next((name for pattern, name in PERIODS if re.search(pattern, cleaned)), "year")
    yearly = amount * config.ANNUAL_MULTIPLIERS[period]
    floor = config.MIN_ANNUAL_SALARY.get(currency, 0)
    if yearly < floor:
        return None, (f"'{text}' reads as {yearly:,.0f} {currency} a year, too low for a yearly salary; "
                      f"write it like '12 LPA' or '45,000 a year'")
    note = "" if period == "year" else f"read as {amount:,.0f} {currency} a {period}, times {config.ANNUAL_MULTIPLIERS[period]}"
    return round(yearly), note


def position_of(budget: float, p25: float, median: float, p75: float) -> BudgetPosition:
    if budget < p25:
        return "below the middle 50%"
    if budget < median:
        return "lower half"
    if budget <= p75:
        return "upper half"
    return "above the middle 50%"


def budget_check(text: str | None, currency: str, salaries: list[float]) -> BudgetCheck | None:
    """Compare the stated budget with the disclosed salaries (the same values as the salary stats)."""
    if not text or not text.strip():
        return None
    yearly, note = read_budget(text.strip(), currency)
    check = BudgetCheck(text=text.strip(), yearly=yearly, currency=currency, n_compared=len(salaries), note=note)
    if yearly is None:
        return check
    if not salaries:
        check.note = "no disclosed salaries to compare with"
        return check
    p25, mid, p75 = percentile(salaries, 25), percentile(salaries, 50), percentile(salaries, 75)
    assert p25 is not None and mid is not None and p75 is not None  # salaries is not empty
    check.position = position_of(yearly, p25, mid, p75)
    check.share_below = share(sum(value < yearly for value in salaries), len(salaries))
    if len(salaries) < config.SALARY_MEDIUM_MIN:
        thin = f"only {len(salaries)} disclosed salaries, so this is directional only"
        check.note = f"{note}; {thin}" if note else thin
    return check


def describe(check: BudgetCheck) -> str:
    """One plain sentence for the brief, written by code."""
    if check.yearly is None:
        return f"Budget '{check.text}' was not compared: {check.note}."
    if check.position == "not compared":
        return f"Budget '{check.text}' ({check.yearly:,.0f} {check.currency} a year) was not compared: {check.note}."
    share_pct = round((check.share_below or 0) * 100)
    text = (f"Your budget of {check.yearly:,.0f} {check.currency} a year ('{check.text}') is in the {check.position} "
            f"of disclosed salaries: {share_pct}% of the {check.n_compared} disclosed salaries are lower.")
    if check.position.startswith(("below", "above")):
        text = text.replace(f"is in the {check.position}", f"is {check.position}")
    return text + (f" Note: {check.note}." if check.note else "")
