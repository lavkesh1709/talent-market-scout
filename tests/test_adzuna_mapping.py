"""Mapping real Adzuna responses (saved fixtures) and odd results to `Job`."""

from datetime import timezone

from conftest import load_fixture
from talent_scout.tools.adzuna_client import RawResponse, describe_error, map_job, map_results, parse_date


def test_real_india_page_maps_all_postings() -> None:
    body = load_fixture("in_data_analyst_bangalore_p1")["body"]
    jobs, skipped = map_results(body)
    assert len(jobs) == 50 and skipped == 0
    assert body["count"] == 198
    first = jobs[0]
    assert first.title and first.company and first.location
    assert first.created is not None and first.created.tzinfo == timezone.utc
    assert all(job.salary_is_predicted is False for job in jobs)  # "0" in the raw data
    assert sum(job.salary_min is not None for job in jobs) == 5  # most Indian postings disclose no pay


def test_urls_drop_the_query_string_that_holds_the_app_id() -> None:
    jobs, _ = map_results(load_fixture("in_data_analyst_bangalore_p1")["body"])
    assert all(job.url and "?" not in job.url and "utm_" not in job.url for job in jobs)


def test_real_us_page_has_mostly_predicted_salaries() -> None:
    jobs, _ = map_results(load_fixture("us_software_engineer_austin_rpp100")["body"])
    assert len(jobs) == 50  # asked for 100: the API caps a page at 50
    assert sum(job.salary_is_predicted is True for job in jobs) == 46
    assert all(job.salary_min is not None for job in jobs)


def test_zero_results_fixture() -> None:
    body = load_fixture("gb_zero_results")["body"]
    assert body["count"] == 0
    assert map_results(body) == ([], 0)


def test_unsupported_country_error_is_readable() -> None:
    fixture = load_fixture("error_bad_country")
    message = describe_error(RawResponse(status=fixture["status"], body=fixture["body"]))
    assert message is not None and "404" in message and "supported ISO 3166 country codes" in message


def test_missing_id_or_title_is_skipped_and_counted() -> None:
    body = {"results": [{"id": "1", "title": "Data Analyst"}, {"title": "no id"}, {"id": "3"}, "not a dict"]}
    jobs, skipped = map_results(body)
    assert [job.id for job in jobs] == ["1"] and skipped == 3


def test_odd_fields_are_tolerated() -> None:
    job = map_job(
        {
            "id": 42,
            "title": "  <strong>Data</strong>   Analyst ",
            "company": "not a dict",
            "location": {"display_name": "Pune"},
            "description": None,
            "created": "yesterday",
            "salary_min": "55000",
            "salary_max": "n/a",
            "salary_is_predicted": "maybe",
        }
    )
    assert job is not None
    assert job.id == "42" and job.title == "Data Analyst"
    assert job.company is None and job.location == "Pune" and job.description == ""
    assert job.created is None
    assert job.salary_min == 55000.0 and job.salary_max is None
    assert job.salary_is_predicted is None


def test_zero_or_negative_salary_is_treated_as_missing() -> None:
    job = map_job({"id": "1", "title": "x", "salary_min": 0, "salary_max": -5})
    assert job is not None and job.salary_min is None and job.salary_max is None


def test_parse_date() -> None:
    assert parse_date("2026-12-01T07:05:49Z").isoformat() == "2026-12-01T07:05:49+00:00"
    for bad in (None, "", "2026-13-45", 12345):
        assert parse_date(bad) is None
