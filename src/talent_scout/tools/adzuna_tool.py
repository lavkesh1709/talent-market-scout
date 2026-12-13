"""The `search_jobs` LangChain tool: what the model sees and calls.

The model only ever gets a short text summary. In the graph, `execute_tools` (M4) reads the
model's tool_calls and calls the client directly, so full postings go into state instead of
into the message history (DESIGN.md 5.4).
"""

from pathlib import Path

from langchain_core.tools import tool

from talent_scout import config
from talent_scout.tools.adzuna_client import AdzunaClient, FetchResult

_client: AdzunaClient | None = None


def get_client() -> AdzunaClient:
    """One shared client per process, built from settings, so the call counter covers the whole run."""
    global _client
    if _client is None:
        settings = config.load_settings()
        _client = AdzunaClient(
            settings.adzuna_app_id,
            settings.adzuna_app_key,
            cache_dir=Path(config.ADZUNA_CACHE_DIR) if settings.adzuna_cache else None,
            max_calls=settings.max_adzuna_calls_per_run,
        )
    return _client


def close_client() -> None:
    """Close the shared HTTP connection at the end of a run."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


def calls_used() -> int:
    """Live Adzuna requests made in this process (0 if the client was never needed)."""
    return _client.calls_made if _client is not None else 0


def summarize(what: str, where: str, page: int, result: FetchResult) -> str:
    """Short, model-readable outcome of one search page (no posting text)."""
    if result.error:
        return result.error
    label = f"query='{what}' where='{where}' page={page}"
    if not result.jobs:
        return f"{label}: 0 results for this query"
    total = f" of {result.total_count} total matches" if result.total_count is not None else ""
    more = page * config.ADZUNA_RESULTS_PER_PAGE < (result.total_count or 0)
    return f"{label}: {len(result.jobs)} postings{total}; " + ("more pages available" if more else "no more pages")


@tool
def search_jobs(what: str, where: str, country: str, page: int = 1, max_days_old: int | None = None) -> str:
    """Search Adzuna job postings. Returns a short text summary; full postings are stored by the caller.

    Args:
        what: Job title or keywords, e.g. "data analyst".
        where: City or region, e.g. "Bangalore". Use "" to search the whole country.
        country: Two-letter Adzuna country code, e.g. "in", "us", "gb".
        page: Results page, starting at 1. Each page holds up to 50 postings.
        max_days_old: Only postings created in the last N days. Omit for no limit.
    """
    result = get_client().fetch(what, where, country, page, max_days_old)
    return summarize(what, where, page, result)
