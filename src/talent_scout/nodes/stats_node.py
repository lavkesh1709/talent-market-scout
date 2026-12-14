"""`compute_stats` node: code only. Every number in the brief comes from here or from skill counts."""

from datetime import datetime, timezone

from talent_scout import config, stats
from talent_scout.budget import budget_check
from talent_scout.state import State


def compute_stats(state: State) -> dict:
    jobs = state.get("jobs_relevant", [])
    country = state["search_plan"].country_code
    currency = config.COUNTRY_CURRENCY.get(country, "local currency")
    result = stats.market_stats(jobs, state.get("counts", {}), currency, now=datetime.now(timezone.utc),
                                market_total=state.get("market_total"))
    # The user's budget, if any, against the same disclosed salaries as the salary figures (budget.py).
    result.budget = budget_check(state["request"].budget_text, currency, stats.disclosed_salaries(jobs, currency))

    warnings = stats_warnings(result.n_undated, state["request"].currency, currency, result.n_relevant,
                              state["request"].work_mode)
    if result.salary.n_not_annual:
        warnings.append(not_annual_warning(result.salary.n_not_annual, currency))
    s = result.salary
    salary_text = f"median {s.median:,.0f} {currency}" if s.median is not None else "no salary disclosed"
    print(f"-> compute_stats: {result.n_relevant} relevant, {s.n_disclosed} real salaries ({salary_text}), "
          f"{s.n_predicted_excluded} predicted excluded")
    update: dict = {"stats": result}
    if result.budget and result.budget.yearly is not None:
        update["assumptions"] = [f"Read the budget '{result.budget.text}' as {result.budget.yearly:,.0f} {currency} a year"]
    if warnings:
        update["errors"] = warnings
    return update


def stats_warnings(n_undated: int, requested_currency: str | None, currency: str, n_relevant: int = 0,
                   work_mode: str | None = None) -> list[str]:
    """Caveats for run notes. Pure function."""
    warnings: list[str] = []
    if work_mode and work_mode != "any":
        # Adzuna has no work-mode filter, so say plainly that the request was not narrowed.
        warnings.append(f"Work mode '{work_mode}' was requested, but Adzuna cannot filter by work mode, "
                        "so these figures cover postings of every work mode.")
    if 0 < n_relevant < config.MIN_RELEVANT_POSTINGS:
        # Edge case 9: thin data still gets a brief, but the reader must know why everything is Low confidence.
        warnings.append(f"Only {n_relevant} relevant postings (fewer than {config.MIN_RELEVANT_POSTINGS}), "
                        "so every finding has Low confidence.")
    if n_undated:
        warnings.append(f"{n_undated} postings had no date and were left out of the recency figures.")
    requested = (requested_currency or "").strip().upper()
    if requested and requested != currency:
        # D13: never convert; say so instead.
        warnings.append(f"Salaries are shown in {currency} (the search country's currency), not {requested}; no conversion is applied.")
    return warnings


def not_annual_warning(n: int, currency: str) -> str:
    floor = config.MIN_ANNUAL_SALARY.get(currency, 0)
    return (f"{n} stated salaries were below {floor:,} {currency} a year, so they look hourly, daily or monthly; "
            "they were left out of the salary figures.")
