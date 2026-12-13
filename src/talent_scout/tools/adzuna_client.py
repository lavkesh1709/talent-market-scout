"""Adzuna HTTP client: cache, call budget, retries, and mapping to `Job`.

The client returns data (a `FetchResult`), never raises into the graph.
The `@tool` wrapper in adzuna_tool.py turns that data into a short text for the model.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    Retrying,
    retry_if_exception_type,
    retry_if_result,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import wait_base

from talent_scout import config
from talent_scout.models import Job

QUOTA_MESSAGE = "ERROR: Adzuna key inactive or quota exhausted"


@dataclass
class RawResponse:
    """What one Adzuna request produced: an HTTP status and JSON body, or a transport error."""

    status: int | None
    body: dict[str, Any] | None
    from_cache: bool = False
    error: str | None = None  # set for timeouts, network failures and the call cap


@dataclass
class FetchResult:
    """Normalised postings from one search page, or an error string the model can read."""

    jobs: list[Job] = field(default_factory=list)
    total_count: int | None = None  # Adzuna's `count`: total matches across all pages
    error: str | None = None
    from_cache: bool = False
    skipped: int = 0  # results dropped because they had no id or title


class CallCapReached(Exception):
    """The per-run budget of live Adzuna calls is used up (DESIGN.md 6.3)."""


def _is_transient(response: httpx.Response) -> bool:
    return response.status_code == 429 or response.status_code >= 500


class AdzunaClient:
    """Talks to the Adzuna search API. One instance per run, so `calls_made` is the per-run counter."""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        cache_dir: Path | None = Path(config.ADZUNA_CACHE_DIR),
        max_calls: int = config.DEFAULT_MAX_ADZUNA_CALLS_PER_RUN,
        http: httpx.Client | None = None,
        wait: wait_base | None = None,
    ) -> None:
        self._auth = {"app_id": app_id, "app_key": app_key}
        self.cache_dir = cache_dir  # None disables the cache
        self.max_calls = max_calls
        self.calls_made = 0  # live HTTP requests sent, retries included: each one spends quota
        self._http = http or httpx.Client(timeout=config.ADZUNA_TIMEOUT_SECONDS)
        # Tests pass wait_none() so retries do not sleep.
        self._wait = wait or wait_exponential_jitter(initial=1, max=8)

    # ---- public API ----

    def close(self) -> None:
        self._http.close()

    def fetch(
        self, what: str, where: str, country: str, page: int = 1, max_days_old: int | None = None
    ) -> FetchResult:
        """Search one page. Never raises: problems come back as `FetchResult.error`."""
        country = (country or "").strip().lower()
        if country not in config.SUPPORTED_COUNTRIES:
            supported = ", ".join(sorted(config.SUPPORTED_COUNTRIES))
            return FetchResult(error=f"ERROR: country '{country}' is not supported by Adzuna. Use one of: {supported}")
        if page < 1:
            return FetchResult(error="ERROR: page must be 1 or more")

        params: dict[str, Any] = {"what": what, "where": where, "results_per_page": config.ADZUNA_RESULTS_PER_PAGE}
        if max_days_old:
            params["max_days_old"] = max_days_old

        raw = self.get_raw(country, page, params)
        error = describe_error(raw)
        if error:
            return FetchResult(error=error, from_cache=raw.from_cache)

        jobs, skipped = map_results(raw.body or {})
        count = (raw.body or {}).get("count")
        return FetchResult(
            jobs=jobs,
            total_count=count if isinstance(count, int) else None,
            from_cache=raw.from_cache,
            skipped=skipped,
        )

    def get_raw(self, country: str, page: int, params: dict[str, Any]) -> RawResponse:
        """Cached, budgeted, retried request. Returns the raw JSON so scripts can save fixtures."""
        cache_file = self._cache_file(country, page, params)
        if cache_file and cache_file.exists():
            return RawResponse(status=200, body=json.loads(cache_file.read_text(encoding="utf-8")), from_cache=True)

        try:
            response = self._send_with_retries(country, page, params)
        except CallCapReached:
            return RawResponse(
                status=None,
                body=None,
                error=f"ERROR: Adzuna call limit for this run reached ({self.max_calls}). "
                "Stop searching and use the postings already found.",
            )
        except httpx.TransportError as exc:
            # Only the exception type: its message can contain the URL, which holds the API key.
            return RawResponse(status=None, body=None, error=f"ERROR: Adzuna unreachable ({type(exc).__name__})")

        body = _json_or_none(response)
        if response.status_code == 200 and body is not None and cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(body), encoding="utf-8")
        return RawResponse(status=response.status_code, body=body)

    # ---- internals ----

    def _send_with_retries(self, country: str, page: int, params: dict[str, Any]) -> httpx.Response:
        # Retry 429, 5xx and network errors with exponential backoff and jitter (DESIGN.md 6.2).
        # The last response is returned even if still transient, so the caller can describe it.
        retrying = Retrying(
            stop=stop_after_attempt(config.ADZUNA_MAX_ATTEMPTS),
            wait=self._wait,
            retry=retry_if_exception_type(httpx.TransportError) | retry_if_result(_is_transient),
            retry_error_callback=lambda state: state.outcome.result(),
        )
        return retrying(self._send_once, country, page, params)

    def _send_once(self, country: str, page: int, params: dict[str, Any]) -> httpx.Response:
        if self.calls_made >= self.max_calls:
            raise CallCapReached
        self.calls_made += 1
        url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"
        return self._http.get(url, params={**self._auth, **params}, headers={"Accept": "application/json"})

    def _cache_file(self, country: str, page: int, params: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        # Key on everything that changes the answer (never on the secret auth params).
        key = json.dumps({"country": country, "page": page, **params}, sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


# ---- response handling (pure functions, tested with fixtures) ----


def describe_error(raw: RawResponse) -> str | None:
    """Turn a failed request into a readable error string, or None if it succeeded."""
    if raw.error:
        return raw.error
    if raw.status == 200 and raw.body is not None:
        return None
    if raw.status in (401, 403):
        return QUOTA_MESSAGE
    if raw.status == 429:
        return f"ERROR: Adzuna rate limited after {config.ADZUNA_MAX_ATTEMPTS} attempts"
    if raw.status is not None and raw.status >= 500:
        return f"ERROR: Adzuna server error {raw.status} after {config.ADZUNA_MAX_ATTEMPTS} attempts"
    detail = (raw.body or {}).get("display") or (raw.body or {}).get("exception") or "no details"
    return f"ERROR: Adzuna rejected the request ({raw.status}): {detail}"


def map_results(body: dict[str, Any]) -> tuple[list[Job], int]:
    """Map Adzuna `results` to `Job`s. Results without an id or title are skipped and counted."""
    jobs: list[Job] = []
    skipped = 0
    results = body.get("results")
    for item in results if isinstance(results, list) else []:
        job = map_job(item) if isinstance(item, dict) else None
        if job is None:
            skipped += 1
        else:
            jobs.append(job)
    return jobs, skipped


def map_job(item: dict[str, Any]) -> Job | None:
    """Defensive mapping of one result: every field is optional except id and title."""
    job_id = _text(item.get("id"))
    title = _clean_text(item.get("title"))
    if not job_id or not title:
        return None
    return Job(
        id=job_id,
        title=title,
        company=_clean_text(_nested(item, "company", "display_name")) or None,
        location=_clean_text(_nested(item, "location", "display_name")) or None,
        description=_clean_text(item.get("description")),
        created=parse_date(item.get("created")),
        salary_min=_number(item.get("salary_min")),
        salary_max=_number(item.get("salary_max")),
        salary_is_predicted=_flag(item.get("salary_is_predicted")),
        contract_type=_text(item.get("contract_type")) or None,
        url=_clean_url(item.get("redirect_url")),
    )


def _clean_url(value: Any) -> str | None:
    """Drop the query string: Adzuna puts our app id in utm_source, and briefs are shared with clients."""
    url = _text(value).split("?", 1)[0]
    return url or None


def parse_date(value: Any) -> datetime | None:
    """Parse '2026-12-01T10:00:00Z'. Anything unparseable becomes None (and is excluded from recency stats)."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        # Python 3.10's fromisoformat does not accept a trailing 'Z'.
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any) -> str:
    """Strip HTML tags (Adzuna highlights search terms with <strong>) and collapse whitespace."""
    return _SPACE_RE.sub(" ", _TAG_RE.sub("", _text(value))).strip()


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _nested(item: dict[str, Any], key: str, inner: str) -> Any:
    value = item.get(key)
    return value.get(inner) if isinstance(value, dict) else None


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _flag(value: Any) -> bool | None:
    """Adzuna sends salary_is_predicted as "1"/"0" (or 1/0). Unknown values become None."""
    if isinstance(value, bool):
        return value
    text = _text(value).lower()
    if text in {"1", "true"}:
        return True
    if text in {"0", "false"}:
        return False
    return None


def _json_or_none(response: httpx.Response) -> dict[str, Any] | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None
