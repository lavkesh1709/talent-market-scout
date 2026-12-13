"""The `search_jobs` tool returns short summaries, never posting text."""

import pytest

from talent_scout.models import Job
from talent_scout.tools import adzuna_tool
from talent_scout.tools.adzuna_client import FetchResult


def jobs(n: int) -> list[Job]:
    return [Job(id=str(i), title="Data Analyst", description="long text " * 50) for i in range(n)]


def test_summary_with_more_pages() -> None:
    text = adzuna_tool.summarize("data analyst", "Bangalore", 1, FetchResult(jobs=jobs(50), total_count=198))
    assert text == "query='data analyst' where='Bangalore' page=1: 50 postings of 198 total matches; more pages available"


def test_summary_on_last_page() -> None:
    text = adzuna_tool.summarize("data analyst", "Bangalore", 4, FetchResult(jobs=jobs(48), total_count=198))
    assert text.endswith("no more pages")


def test_summary_zero_results_and_errors() -> None:
    assert adzuna_tool.summarize("x", "y", 1, FetchResult(total_count=0)).endswith("0 results for this query")
    assert adzuna_tool.summarize("x", "y", 1, FetchResult(error="ERROR: boom")) == "ERROR: boom"


def test_tool_schema_matches_the_contract() -> None:
    assert adzuna_tool.search_jobs.name == "search_jobs"
    assert set(adzuna_tool.search_jobs.args) == {"what", "where", "country", "page", "max_days_old"}


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def fetch(self, *args: object) -> FetchResult:
        self.calls.append(args)
        return FetchResult(jobs=jobs(3), total_count=3)


def test_tool_invoke_returns_summary_only(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient()
    monkeypatch.setattr(adzuna_tool, "_client", fake)
    text = adzuna_tool.search_jobs.invoke({"what": "data analyst", "where": "Pune", "country": "in"})
    assert fake.calls == [("data analyst", "Pune", "in", 1, None)]
    assert "3 postings" in text and "long text" not in text
