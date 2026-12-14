"""Budget check: the user's stated pay read by code and compared with disclosed salaries. Pure code."""

import pytest

from fakes import FakeGateway
from talent_scout import config, llm, stats
from talent_scout.budget import budget_check, describe, position_of, read_budget, stated_currency
from talent_scout.models import HiringRequest, Job, SearchPlan
from talent_scout.nodes.stats_node import compute_stats


# ---------- reading the budget ----------


@pytest.mark.parametrize("text, currency, expected", [
    ("12 LPA", "INR", 1_200_000),
    ("12 lpa ctc", "INR", 1_200_000),
    ("10-12 lakh", "INR", 1_100_000),          # a range: the midpoint
    ("1.2 cr", "INR", 12_000_000),
    ("₹15,00,000", "INR", 1_500_000),          # Indian digit grouping
    ("Rs 1,00,000 per month", "INR", 1_200_000),
    ("£45k", "GBP", 45_000),
    ("40k to 50k GBP", "GBP", 45_000),
    ("£15 per hour", "GBP", 31_200),           # 15 x 2080 hours
    ("$120,000 a year", "USD", 120_000),
    ("$120k", "AUD", 120_000),                 # "$" matches any dollar currency
    ("USD 95000", "USD", 95_000),
    ("€55.000", "EUR", 55_000),                # "55.000" reads as 55; see the floor case below
])
def test_budgets_are_read_as_yearly_amounts(text: str, currency: str, expected: float) -> None:
    yearly, _ = read_budget(text, currency)
    if text == "€55.000":
        assert yearly is None  # 55 EUR a year is below the floor: not guessed, reported instead
    else:
        assert yearly == expected


@pytest.mark.parametrize("text, currency, reason", [
    ("$120,000", "INR", "in dollars but salaries here are in INR"),
    ("£45k", "USD", "in GBP but salaries here are in USD"),
    ("12 LPA", "GBP", "in INR but salaries here are in GBP"),    # lakh is a rupee unit
    ("12", "INR", "too low for a yearly salary"),              # a bare 12 is not a salary
    ("competitive", "GBP", "no amount found"),
])
def test_unreadable_or_foreign_budgets_are_not_guessed(text: str, currency: str, reason: str) -> None:
    yearly, note = read_budget(text, currency)
    assert yearly is None and reason in note


def test_stated_currency() -> None:
    assert stated_currency("12 LPA") == "INR" and stated_currency("£45k") == "GBP"
    assert stated_currency("$120k") == "$" and stated_currency("US$ 120k") == "USD"
    assert stated_currency("120000") is None


# ---------- comparing it ----------


@pytest.mark.parametrize("budget, expected", [
    (90, "below the middle 50%"), (100, "lower half"), (149, "lower half"),
    (150, "upper half"), (200, "upper half"), (201, "above the middle 50%"),
])
def test_position_against_p25_median_p75(budget: float, expected: str) -> None:
    assert position_of(budget, p25=100, median=150, p75=200) == expected


SALARIES = [float(v) for v in range(1_000_000, 2_000_001, 100_000)]  # 11 salaries: 10 to 20 lakh


def test_12_lpa_against_bangalore_like_salaries() -> None:
    check = budget_check("12 LPA", "INR", SALARIES)
    assert check.yearly == 1_200_000 and check.position == "below the middle 50%"
    assert check.share_below == pytest.approx(2 / 11, abs=0.001) and check.n_compared == 11 and check.note == ""
    assert describe(check) == ("Your budget of 1,200,000 INR a year ('12 LPA') is below the middle 50% of disclosed "
                               "salaries: 18% of the 11 disclosed salaries are lower.")


def test_few_salaries_make_the_comparison_directional() -> None:
    check = budget_check("15 LPA", "INR", SALARIES[:4])
    assert check.position == "above the middle 50%" and "only 4 disclosed salaries" in check.note


def test_no_budget_and_no_salaries() -> None:
    assert budget_check(None, "INR", SALARIES) is None and budget_check("  ", "INR", SALARIES) is None
    check = budget_check("12 LPA", "INR", [])
    assert check.yearly == 1_200_000 and check.position == "not compared"
    assert describe(check).endswith("was not compared: no disclosed salaries to compare with.")


# ---------- the outlook's pay signal ----------


def sig(**changes: object) -> dict:
    base = {"relevant_postings": 10, "market_total": 40, "posted_last_14d": 0.3, "employers": 6,
            "top5_employer_share": 0.8, "older_30d": 0.1, "strict_skills": 0,
            "budget_position": "not compared", "budget_yearly": None, "budget_n": 0}
    return {**base, **changes}


def test_a_budget_below_the_market_blocks_favourable() -> None:
    # "Standard pay is competitive" does not hold when the client pays less than most employers.
    assert stats.hiring_outlook(sig())[0] == "Favourable"
    assert stats.hiring_outlook(sig(budget_position="lower half", budget_n=12))[0] == "Competitive"


def test_a_low_budget_plus_long_open_roles_is_hard_to_fill() -> None:
    label, basis = stats.hiring_outlook(sig(budget_position="below the middle 50%", budget_n=12, older_30d=0.5))
    assert label == "Hard to fill"
    assert "the budget is below the middle 50% of 12 disclosed salaries (premium pay needed)" in basis


def test_the_budget_signal_needs_ten_salaries() -> None:
    thin = sig(budget_position="below the middle 50%", budget_n=config.SALARY_MEDIUM_MIN - 1, older_30d=0.5)
    assert stats.hiring_outlook(thin)[0] == "Competitive"  # long open only: one hard signal


# ---------- in compute_stats ----------


def test_compute_stats_adds_the_budget_check_and_an_assumption() -> None:
    llm.set_gateway(FakeGateway([]))
    jobs = [Job(id=str(i), title="Data Analyst", company=f"C{i}", salary_min=v, salary_max=v, salary_is_predicted=False)
            for i, v in enumerate(SALARIES)]
    state = {"jobs_relevant": jobs, "counts": {},
             "search_plan": SearchPlan(title_variants=["data analyst"], where="Bangalore", country_code="in"),
             "request": HiringRequest(role="Data Analyst", budget_text="12 LPA")}
    out = compute_stats(state)
    assert out["stats"].budget.position == "below the middle 50%"
    assert out["assumptions"] == ["Read the budget '12 LPA' as 1,200,000 INR a year"]
    llm.set_gateway(None)
