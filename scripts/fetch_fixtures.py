"""Milestone M1: capture real Adzuna responses into fixtures/ and print 5 postings.

Budget rule (DESIGN.md 6.3): at most 6 live calls in total. A fixture that already
exists is never fetched again, and the client itself refuses a 7th request.
Run from the repo root:  python scripts/fetch_fixtures.py
"""

import json
import sys
from pathlib import Path

from talent_scout.config import ConfigError, load_settings
from talent_scout.tools.adzuna_client import AdzunaClient, RawResponse, map_results

FIXTURES = Path("fixtures")
LIVE_CALL_BUDGET = 6

# name -> (country, page, params). Each one answers a question from DESIGN.md 6.1.
REQUESTS: dict[str, tuple[str, int, dict]] = {
    # main fields, `count`, salaries in India
    "in_data_analyst_bangalore_p1": ("in", 1, {"what": "data analyst", "where": "Bangalore", "results_per_page": 50, "max_days_old": 30}),
    # pagination: same query, page 2
    "in_data_analyst_bangalore_p2": ("in", 2, {"what": "data analyst", "where": "Bangalore", "results_per_page": 50, "max_days_old": 30}),
    # asks for 100 per page to find the real maximum; also US salary data
    "us_software_engineer_austin_rpp100": ("us", 1, {"what": "software engineer", "where": "Austin", "results_per_page": 100}),
    # shape of an empty result
    "gb_zero_results": ("gb", 1, {"what": "qzxvbnm underwater basket weaver", "where": "London", "results_per_page": 50}),
    # error format for an unsupported country
    "error_bad_country": ("xx", 1, {"what": "data analyst", "results_per_page": 50}),
}


def save(name: str, country: str, page: int, params: dict, raw: RawResponse, app_id: str) -> None:
    record = {"request": {"country": country, "page": page, **params}, "status": raw.status, "body": raw.body}
    text = json.dumps(record, indent=2, ensure_ascii=False)
    # Adzuna echoes the app id in every redirect_url (utm_source); fixtures are committed, so redact it.
    text = text.replace(app_id, "APP_ID_REDACTED")
    (FIXTURES / f"{name}.json").write_text(text, encoding="utf-8")


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    FIXTURES.mkdir(exist_ok=True)
    client = AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key, max_calls=LIVE_CALL_BUDGET)

    for name, (country, page, params) in REQUESTS.items():
        if (FIXTURES / f"{name}.json").exists():
            print(f"skip {name}: fixture already saved")
            continue
        raw = client.get_raw(country, page, params)
        if raw.error:
            print(f"stop at {name}: {raw.error}")
            break
        save(name, country, page, params, raw, settings.adzuna_app_id)
        n = len((raw.body or {}).get("results") or [])
        print(f"saved {name}: status={raw.status} results={n} cached={raw.from_cache}")

    print(f"Adzuna calls used: {client.calls_made}")

    first = FIXTURES / "in_data_analyst_bangalore_p1.json"
    if first.exists():
        jobs, _ = map_results(json.loads(first.read_text(encoding="utf-8"))["body"] or {})
        print("\nFirst 5 postings:")
        for job in jobs[:5]:
            salary = f"{job.salary_min}-{job.salary_max} (predicted={job.salary_is_predicted})"
            print(f"- {job.title} | {job.company} | {job.location} | {job.created} | {salary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
