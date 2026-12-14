"""M6: every rule in DESIGN.md section 7 (salary, demand, confidence, outlook signals). Pure code."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import load_fixture
from talent_scout import config, stats
from talent_scout.models import HiringRequest, Job, SearchPlan
from talent_scout.nodes.stats_node import compute_stats, stats_warnings
from talent_scout.tools.adzuna_client import map_results

NOW = datetime(2026, 12, 14, tzinfo=timezone.utc)


def job(i: int = 0, *, lo: float | None = None, hi: float | None = None, predicted: bool | None = False,
        company: str | None = "Acme", title: str = "Data Analyst", days_old: float | None = 1) -> Job:
    created = NOW - timedelta(days=days_old) if days_old is not None else None
    return Job(id=str(i), title=title, company=company, salary_min=lo, salary_max=hi,
               salary_is_predicted=predicted, created=created)


# ---------- 7.1 salary ----------


@pytest.mark.parametrize("period, expected", [("hour", 41_600), ("day", 5_200), ("week", 1_040),
                                              ("month", 240), ("year", 20)])
def test_to_annual(period: str, expected: float) -> None:
    assert stats.to_annual(20, period) == expected


def test_to_annual_rejects_unknown_periods() -> None:
    with pytest.raises(ValueError):
        stats.to_annual(20, "fortnight")


def test_salary_value_is_midpoint_or_the_single_bound() -> None:
    assert stats.salary_value(job(lo=100, hi=200)) == 150
    assert stats.salary_value(job(lo=100)) == 100
    assert stats.salary_value(job(hi=200)) == 200
    assert stats.salary_value(job()) is None


def test_percentile_interpolates_and_handles_edges() -> None:
    values = [10, 20, 30, 40]
    assert stats.percentile(values, 25) == 17.5
    assert stats.median(values) == 25
    assert stats.percentile(values, 75) == 32.5
    assert stats.percentile([7], 25) == 7
    assert stats.percentile([], 50) is None


def test_outliers_below_point_two_or_above_five_times_the_median_are_dropped() -> None:
    values = [100, 100, 100, 19, 20, 500, 501]  # median 100: keep 20..500
    kept, dropped = stats.remove_outliers(values)
    assert sorted(kept) == [20, 100, 100, 100, 500] and dropped == 2


def test_only_real_salaries_count_and_predicted_ones_are_excluded_and_counted() -> None:
    jobs = [job(1, lo=1_000_000, hi=2_000_000), job(2, lo=3_000_000), job(3, lo=999, hi=999, predicted=True),
            job(4, lo=1_200_000, predicted=None),  # unknown flag: "not true", so treated as real
            job(5)]  # no salary
    s = stats.salary_stats(jobs, "INR")
    assert s.n_disclosed == 3 and s.n_predicted_excluded == 1 and s.n_dropped_outliers == 0
    assert s.median == 1_500_000 and s.p25 == 1_350_000 and s.p75 == 2_250_000  # values 1.5M, 3M, 1.2M
    assert s.disclosure_share == 0.6 and s.currency == "INR" and s.period == "year"


def test_no_disclosed_salary_gives_none_fields() -> None:
    s = stats.salary_stats([job(1), job(2, lo=50, predicted=True)], "USD")
    assert (s.median, s.p25, s.p75, s.n_disclosed, s.disclosure_share) == (None, None, None, 0, 0.0)
    assert s.n_predicted_excluded == 1


def test_outlier_removal_inside_salary_stats() -> None:
    jobs = [job(i, lo=v) for i, v in enumerate([1_000_000, 1_100_000, 1_200_000, 150_000, 90_000_000])]
    s = stats.salary_stats(jobs, "INR")
    assert s.n_disclosed == 3 and s.n_dropped_outliers == 2 and s.median == 1_100_000


def test_real_india_fixture_salaries() -> None:
    jobs = map_results(load_fixture("in_data_analyst_bangalore_p1")["body"])[0]
    s = stats.salary_stats(jobs, "INR")
    assert s.n_disclosed == 5 and s.n_predicted_excluded == 0 and s.disclosure_share == 0.1
    assert 500_000 < s.median < 2_500_000


def test_real_us_fixture_excludes_adzuna_predictions() -> None:
    jobs = map_results(load_fixture("us_software_engineer_austin_rpp100")["body"])[0]
    s = stats.salary_stats(jobs, "USD")
    assert s.n_predicted_excluded == 46 and s.n_disclosed == 4 and s.disclosure_share == 0.08


# ---------- 7.2 demand ----------


def test_top_employers_and_concentration() -> None:
    jobs = ([job(i, company="Acme Ltd") for i in range(4)] + [job(10, company="ACME")]
            + [job(20 + i, company=f"Firm {i}") for i in range(6)] + [job(40, company=None)])
    top, concentration = stats.top_employers(jobs)
    assert top[0] == ("Acme Ltd", 5)  # variants of one employer are grouped
    assert len(top) == 5
    assert concentration == round(9 / 12, 3)  # posting without a company stays in the denominator


def test_top_titles_group_case_and_punctuation() -> None:
    jobs = [job(1, title="Data Analyst"), job(2, title="DATA ANALYST"), job(3, title="Data Analyst."),
            job(4, title="BI Analyst")]
    assert stats.top_titles(jobs) == [("Data Analyst", 3), ("BI Analyst", 1)]


def test_recency_excludes_undated_and_clamps_future_dates() -> None:
    jobs = [job(1, days_old=2), job(2, days_old=10), job(3, days_old=20), job(4, days_old=40),
            job(5, days_old=-0.5), job(6, days_old=None)]
    ages, undated = stats.posting_ages(jobs, NOW)
    assert undated == 1 and min(ages) == 0.0
    m = stats.market_stats(jobs, {"found": 9, "unique": 8}, "INR", NOW)
    assert m.n_found == 9 and m.n_unique == 8 and m.n_relevant == 6 and m.n_undated == 1
    assert m.median_age_days == 10.0
    assert m.share_posted_last_14d == 0.6  # 3 of 5 dated postings
    assert m.share_older_30d == 0.2


def test_market_stats_with_no_dates() -> None:
    m = stats.market_stats([job(1, days_old=None)], {}, "INR", NOW)
    assert m.median_age_days is None and m.share_posted_last_14d is None and m.share_older_30d is None


def test_share_never_divides_by_zero() -> None:
    assert stats.share(3, 0) == 0.0 and stats.share(1, 3) == 0.333


# ---------- 7.4 confidence, at every boundary ----------


@pytest.mark.parametrize("n, expected", [(0, "Low"), (14, "Low"), (15, "Medium"), (49, "Medium"),
                                         (50, "High"), (400, "High")])
@pytest.mark.parametrize("metric", ["volume", "recency", "employers", "pay_transparency"])
def test_general_confidence(metric: str, n: int, expected: str) -> None:
    assert stats.confidence(metric, n_relevant=n, n_disclosed=0, n_skills_analysed=0) == (expected, n)


@pytest.mark.parametrize("n, expected", [(0, "Low"), (1, "Low"), (9, "Low"), (10, "Medium"), (29, "Medium"),
                                         (30, "High")])
def test_salary_confidence_uses_disclosed_count(n: int, expected: str) -> None:
    assert stats.confidence("salary", n_relevant=500, n_disclosed=n, n_skills_analysed=500) == (expected, n)


@pytest.mark.parametrize("n, expected", [(0, "Low"), (14, "Low"), (15, "Medium"), (1000, "Medium")])
def test_skills_confidence_is_never_high(n: int, expected: str) -> None:
    assert stats.confidence("skills", n_relevant=1000, n_disclosed=1000, n_skills_analysed=n) == (expected, n)


def test_confidence_thresholds_live_in_config() -> None:
    assert (config.GENERAL_HIGH_MIN, config.GENERAL_MEDIUM_MIN) == (50, 15)
    assert (config.SALARY_HIGH_MIN, config.SALARY_MEDIUM_MIN, config.SKILLS_MEDIUM_MIN) == (30, 10, 15)


# ---------- 7.5 hiring outlook (decided by code) ----------


def test_outlook_signals_are_demand_side_numbers() -> None:
    m = stats.market_stats([job(1, lo=1_000_000, days_old=40), job(2, days_old=5, company="Beta")], {}, "INR", NOW,
                           market_total=1471)
    signals = stats.outlook_signals(m, skill_shares=[0.9, 0.41, 0.4, 0.1], window_days=60)
    assert signals == {
        "relevant_postings": 2, "market_total": 1471, "posted_last_14d": 0.5, "employers": 2,
        "top5_employer_share": 1.0, "older_30d": 0.5,
        "strict_skills": 2,  # strictly more than 40%
    }


def test_long_open_share_is_not_measured_in_a_30_day_search() -> None:
    # A 30-day search cannot contain postings older than 30 days: 0% there is an artefact, not a finding.
    m = stats.market_stats([job(1, days_old=5)], {}, "INR", NOW)
    assert stats.outlook_signals(m, [], window_days=30)["older_30d"] is None
    assert stats.outlook_signals(m, [], window_days=None)["older_30d"] == 0.0  # no date limit: measured


def sig(**changes: object) -> dict:
    """A quiet market: few postings, few employers, nothing fresh, nothing long open."""
    base = {"relevant_postings": 10, "market_total": 40, "posted_last_14d": 0.3, "employers": 6,
            "top5_employer_share": 0.8, "older_30d": 0.1, "strict_skills": 0}
    return {**base, **changes}


def test_a_quiet_market_is_favourable() -> None:
    label, basis = stats.hiring_outlook(sig())
    assert label == "Favourable" and basis == ["only 10 relevant postings, 6 employers and no other demand signal"]


@pytest.mark.parametrize("changes", [
    {"relevant_postings": 79},                                         # high demand
    {"market_total": 1500},                                            # very high demand (one hard signal only)
    {"relevant_postings": 20, "posted_last_14d": 0.6},                 # current demand
    {"employers": 12, "top5_employer_share": 0.3},                     # many employers chasing
    {"older_30d": 0.5},                                                # long open (one hard signal only)
    {"strict_skills": 2},                                              # neither quiet nor demanding
])
def test_any_demand_signal_rules_out_favourable(changes: dict) -> None:
    assert stats.hiring_outlook(sig(**changes))[0] == "Competitive"


def test_the_data_scientist_bangalore_run_is_competitive_not_favourable() -> None:
    # Real run (2026-12-14): the LLM chose Favourable, citing "0% older than 30 days" from a 30-day search.
    label, basis = stats.hiring_outlook(sig(relevant_postings=79, market_total=None, posted_last_14d=0.62,
                                            employers=60, top5_employer_share=0.19, older_30d=None))
    assert label == "Competitive"
    assert basis[0] == "79 relevant postings (high demand: 50 or more)"
    assert "60 employers, the top 5 hold 19% (many employers chasing the same profile)" in basis
    assert basis[-1].startswith("time-to-hire not measured")


@pytest.mark.parametrize("changes", [
    {"older_30d": 0.45, "strict_skills": 3},
    {"older_30d": 0.45, "market_total": 2000},
    {"strict_skills": 4, "market_total": 2000},
])
def test_two_hard_signals_make_it_hard_to_fill(changes: dict) -> None:
    label, basis = stats.hiring_outlook(sig(**changes))
    assert label == "Hard to fill" and len(basis) >= 2


def test_few_fresh_postings_are_not_a_demand_trend() -> None:
    # 3 new ads, all this week: 100% fresh, but too few to call it demand.
    assert stats.hiring_outlook(sig(relevant_postings=3, posted_last_14d=1.0))[0] == "Favourable"


def test_outlook_thresholds_live_in_config() -> None:
    assert (config.HIGH_DEMAND_POSTINGS, config.VERY_HIGH_DEMAND_ADS, config.MANY_EMPLOYERS) == (50, 1000, 10)
    assert (config.FRESH_DEMAND_SHARE, config.SPREAD_TOP5_SHARE, config.LONG_OPEN_SHARE) == (0.5, 0.5, 0.4)
    assert config.STRICT_SKILLS_MIN == 3


# ---------- compute_stats node ----------


def test_compute_stats_node_uses_the_country_currency_and_warns() -> None:
    jobs = map_results(load_fixture("in_data_analyst_bangalore_p1")["body"])[0]
    state = {"jobs_relevant": jobs, "counts": {"found": 100, "unique": 98, "relevant": 50},
             "search_plan": SearchPlan(title_variants=["data analyst"], where="Bangalore", country_code="in"),
             "request": HiringRequest(role="Data Analyst", currency="USD")}
    out = compute_stats(state)
    assert out["stats"].salary.currency == "INR" and out["stats"].n_found == 100
    assert out["errors"] == ["Salaries are shown in INR (the search country's currency), not USD; no conversion is applied."]


def test_stats_warnings() -> None:
    assert stats_warnings(0, None, "INR") == []
    assert stats_warnings(0, "inr", "INR") == []  # same currency, different case: no warning
    assert stats_warnings(3, None, "GBP") == ["3 postings had no date and were left out of the recency figures."]
    assert stats_warnings(0, None, "INR", n_relevant=config.MIN_RELEVANT_POSTINGS) == []


def test_thin_data_gets_a_low_confidence_note_and_low_confidence_everywhere() -> None:
    # Edge case 9: fewer than 15 relevant postings -> still a brief, all Low, and a note saying why.
    assert stats_warnings(0, None, "INR", n_relevant=7) == [
        "Only 7 relevant postings (fewer than 15), so every finding has Low confidence."]
    for ref in ("volume", "recency", "employers", "salary", "skills", "pay_transparency"):
        assert stats.confidence(ref, 7, 7, 7)[0] == "Low"



# ---------- salaries that are not annual (assignment edge case: hourly vs annual) ----------


def test_non_annual_salaries_are_left_out_and_counted() -> None:
    # Real cases from cached Adzuna data: GBP 14 (hourly), GBP 350 (a day rate), GBP 4,160 (likely monthly).
    jobs = [job(1, lo=14), job(2, lo=350), job(3, lo=4_160), job(4, lo=30_000, hi=34_000), job(5, lo=40_000)]
    s = stats.salary_stats(jobs, "GBP")
    assert s.n_not_annual == 3 and s.n_disclosed == 2 and s.median == 36_000 and s.n_dropped_outliers == 0


def test_a_role_paid_mostly_hourly_does_not_report_an_hourly_median() -> None:
    # The garbage case this rule exists for: without the floor the median would be "13 GBP a year".
    jobs = [job(i, lo=v) for i, v in enumerate([12, 13, 14, 25_000])]
    s = stats.salary_stats(jobs, "GBP")
    assert s.n_not_annual == 3 and s.median == 25_000 and s.n_disclosed == 1


def test_unknown_currency_has_no_floor() -> None:
    assert stats.split_implausible([14.0, 50_000.0], "local currency") == ([14.0, 50_000.0], 0)


def test_floors_cover_every_supported_currency() -> None:
    assert set(config.COUNTRY_CURRENCY.values()) == set(config.MIN_ANNUAL_SALARY)


def test_non_annual_salaries_are_explained_in_run_notes() -> None:
    from talent_scout.nodes.stats_node import compute_stats

    state = {"jobs_relevant": [job(1, lo=14), job(2, lo=40_000)], "counts": {},
             "request": HiringRequest(role="Healthcare Assistant", country_code="gb"),
             "search_plan": SearchPlan(title_variants=["healthcare assistant"], where="", country_code="gb")}
    out = compute_stats(state)
    assert out["errors"] == ["Only 2 relevant postings (fewer than 15), so every finding has Low confidence.",
                             "1 stated salaries were below 8,000 GBP a year, so they look hourly, daily or monthly; "
                             "they were left out of the salary figures."]



def test_a_requested_work_mode_is_flagged_as_not_filtered() -> None:
    assert stats_warnings(0, None, "INR", work_mode="remote") == [
        "Work mode 'remote' was requested, but Adzuna cannot filter by work mode, "
        "so these figures cover postings of every work mode."]
    assert stats_warnings(0, None, "INR", work_mode="any") == []
    assert stats_warnings(0, None, "INR", work_mode=None) == []


def test_long_open_share_counts_only_the_last_60_days() -> None:
    # A broadened search (120 days or no limit) adds old postings by its length alone: they must not count.
    recent = [job(i, days_old=d) for i, d in enumerate([5, 10, 20, 40, 50])]   # 2 of 5 older than 30 days
    older = [job(10 + i, days_old=d) for i, d in enumerate([70, 90, 110, 200])]  # outside the 60-day window
    m60 = stats.market_stats(recent, {}, "INR", NOW)
    m_broad = stats.market_stats(recent + older, {}, "INR", NOW)
    assert m60.share_older_30d == m_broad.share_older_30d == 0.4
    assert m_broad.median_age_days == 50.0  # other recency stats still use every dated posting
    assert stats.market_stats(older, {}, "INR", NOW).share_older_30d is None  # nothing recent: not measured
