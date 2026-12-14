"""Client behaviour with a mocked HTTP layer: retries, cache, call cap, errors. No real network."""

from pathlib import Path

import socket

import httpx
import pytest
from tenacity import wait_none

from conftest import load_fixture
from talent_scout.tools.adzuna_client import QUOTA_MESSAGE, AdzunaClient, FetchResult

SECRET_KEY = "super-secret-key"
OK_BODY = load_fixture("in_data_analyst_bangalore_p1")["body"]


def make_client(
    responses: list[httpx.Response | Exception], tmp_path: Path, max_calls: int = 12, cache: bool = True
) -> tuple[AdzunaClient, list[httpx.Request]]:
    """A client whose HTTP layer replays `responses` in order and records each request."""
    sent: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client = AdzunaClient(
        "app-id",
        SECRET_KEY,
        cache_dir=tmp_path / "cache" if cache else None,
        max_calls=max_calls,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        wait=wait_none(),  # no sleeping between retries in tests
    )
    return client, sent


def ok() -> httpx.Response:
    return httpx.Response(200, json=OK_BODY)


def fetch(client: AdzunaClient) -> FetchResult:
    return client.fetch("data analyst", "Bangalore", "in")


def test_success_builds_url_and_params(tmp_path: Path) -> None:
    client, sent = make_client([ok()], tmp_path)
    result = client.fetch("data analyst", "Bangalore", "IN", page=2, max_days_old=30)
    assert result.error is None and len(result.jobs) == 50 and result.total_count == 198
    request = sent[0]
    assert request.url.path == "/v1/api/jobs/in/search/2"
    assert request.url.params["what"] == "data analyst"
    assert request.url.params["results_per_page"] == "50"
    assert request.url.params["max_days_old"] == "30"
    assert client.calls_made == 1


def test_retries_429_then_succeeds(tmp_path: Path) -> None:
    client, sent = make_client([httpx.Response(429), httpx.Response(429), ok()], tmp_path)
    result = fetch(client)
    assert result.error is None and len(sent) == 3 and client.calls_made == 3


def test_gives_up_after_three_server_errors(tmp_path: Path) -> None:
    client, sent = make_client([httpx.Response(503)] * 3, tmp_path)
    result = fetch(client)
    assert result.error == "ERROR: Adzuna server error 503 after 3 attempts"
    assert len(sent) == 3


def test_rate_limited_after_three_attempts(tmp_path: Path) -> None:
    client, _ = make_client([httpx.Response(429)] * 3, tmp_path)
    assert fetch(client).error == "ERROR: Adzuna rate limited after 3 attempts"


def test_timeouts_are_retried_and_never_leak_the_key(tmp_path: Path) -> None:
    timeouts = [httpx.ReadTimeout("timed out reading https://...app_key=" + SECRET_KEY)] * 3
    client, sent = make_client(timeouts, tmp_path)
    result = fetch(client)
    assert result.error == "ERROR: Adzuna unreachable (ReadTimeout)"
    assert SECRET_KEY not in result.error
    assert len(sent) == 3


@pytest.mark.parametrize("status", [401, 403])
def test_auth_or_quota_errors_are_not_retried(tmp_path: Path, status: int) -> None:
    client, sent = make_client([httpx.Response(status, json={"exception": "AUTH_FAIL"})], tmp_path)
    assert fetch(client).error == QUOTA_MESSAGE
    assert len(sent) == 1


def test_bad_request_shows_adzuna_message(tmp_path: Path) -> None:
    client, _ = make_client([httpx.Response(400, json={"exception": "BAD", "display": "bad param"})], tmp_path)
    assert fetch(client).error == "ERROR: Adzuna rejected the request (400): bad param"


def test_unsupported_country_makes_no_call(tmp_path: Path) -> None:
    client, sent = make_client([], tmp_path)
    result = client.fetch("data analyst", "Lagos", "ng")
    assert result.error is not None and "not supported" in result.error and "gb" in result.error
    assert sent == [] and client.calls_made == 0


def test_cache_hit_makes_no_call(tmp_path: Path) -> None:
    client, sent = make_client([ok()], tmp_path)
    first = fetch(client)
    second = fetch(client)
    assert not first.from_cache and second.from_cache
    assert len(second.jobs) == 50 and len(sent) == 1


def test_cache_is_shared_across_clients_but_errors_are_not_cached(tmp_path: Path) -> None:
    failing, _ = make_client([httpx.Response(400, json={})], tmp_path)
    assert fetch(failing).error is not None
    later, sent = make_client([ok()], tmp_path)
    assert fetch(later).error is None and len(sent) == 1  # the 400 was not cached
    again, sent_again = make_client([], tmp_path)
    assert fetch(again).from_cache and sent_again == []


def test_cache_key_never_contains_the_key(tmp_path: Path) -> None:
    client, _ = make_client([ok()], tmp_path)
    fetch(client)
    files = list((tmp_path / "cache").glob("*.json"))
    assert len(files) == 1 and SECRET_KEY not in files[0].name


def test_call_cap_stops_live_calls(tmp_path: Path) -> None:
    client, sent = make_client([ok(), ok()], tmp_path, max_calls=1, cache=False)
    assert fetch(client).error is None
    capped = fetch(client)
    assert capped.error is not None and "call limit for this run reached (1)" in capped.error
    assert len(sent) == 1


def test_call_cap_also_bounds_retries(tmp_path: Path) -> None:
    client, sent = make_client([httpx.Response(503)] * 3, tmp_path, max_calls=2, cache=False)
    result = fetch(client)
    assert result.error is not None and "call limit" in result.error
    assert len(sent) == 2


def test_tests_cannot_reach_the_network() -> None:
    with pytest.raises(RuntimeError, match="disabled in tests"):
        httpx.get("https://api.adzuna.com/v1/api/jobs/gb/search/1")
    with pytest.raises(RuntimeError, match="disabled in tests"):  # raw sockets to the outside too
        socket.socket().connect(("8.8.8.8", 53))
