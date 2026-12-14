"""Constants (DESIGN.md section 10) and environment loading.

Every tunable number lives here so decisions are easy to find and explain.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

# --- Clarification (D1) ---
MAX_CLARIFY_ROUNDS = 2

# --- Search and broadening (D2 to D5) ---
MIN_RELEVANT_POSTINGS = 15
MAX_BROADEN_RETRIES = 2
TARGET_POSTINGS = 100
# 60, not 30: a 30-day search cannot contain postings open longer than 30 days, so the outlook could not
# measure time-to-hire, and "posted in the last 14 days" was about half of any 30-day window anyway.
DEFAULT_MAX_DAYS_OLD = 60
MAX_TOOL_CALLS_PER_ROUND = 6

# Relevance filter: distinct titles per LLM call. Titles are short, so big batches keep calls low (section 2.1).
RELEVANCE_BATCH_SIZE = 150

# Briefs are written to outputs/<thread_id>/brief.json and brief.md (git-ignored).
OUTPUT_DIR = "outputs"

# --- Brief validation loop (D6) ---
MAX_BRIEF_ATTEMPTS = 3

# --- Analysis (D7) ---
BATCH_SIZE = 25
MAX_POSTINGS_ANALYSED = 400
SAMPLE_SEED = 42  # fixed seed so sampling above the cap is reproducible

# --- Confidence thresholds (section 7.4; applied by code, never by the LLM) ---
# volume, recency, employers, pay_transparency: n = relevant postings analysed
GENERAL_HIGH_MIN = 50
GENERAL_MEDIUM_MIN = 15
# salary: n = n_disclosed
SALARY_HIGH_MIN = 30
SALARY_MEDIUM_MIN = 10
# skills: capped at Medium because descriptions are truncated snippets (D11)
SKILLS_MEDIUM_MIN = 15

# --- Statistics rules (section 7) ---
# One search = one country = one currency (D13); never converted.
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR",
    "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN",
    "sg": "SGD", "us": "USD", "za": "ZAR",
}
# Multipliers to an annual figure (section 7.1). Adzuna returns annual figures, so "year" is used in practice.
ANNUAL_MULTIPLIERS = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
TOP_EMPLOYERS_KEPT = 5
TOP_TITLES_KEPT = 10
# Adzuna has no salary-period field and its figures should be annual, but about 1.4% of real salaries in our
# cached data are clearly hourly, daily or monthly (e.g. GBP 14, GBP 350, INR 5,000). A value below this
# floor cannot be a full-time annual salary in that currency, so it is left out and counted, never converted
# by guesswork. Floors are deliberately low (well under each country's annual minimum wage).
MIN_ANNUAL_SALARY = {
    "AUD": 15_000, "BRL": 10_000, "CAD": 15_000, "CHF": 20_000, "EUR": 8_000, "GBP": 8_000, "INR": 100_000,
    "MXN": 50_000, "NZD": 15_000, "PLN": 25_000, "SGD": 10_000, "USD": 10_000, "ZAR": 30_000,
}
OUTLIER_LOW_FACTOR = 0.2   # drop salaries below 0.2x the median
OUTLIER_HIGH_FACTOR = 5.0  # drop salaries above 5x the median
TOP_SKILLS_KEPT = 15
MIN_POSTINGS_FOR_SKILL_RECOMMENDATION = 2
MAX_RECOMMENDED_SKILLS = 5  # a job description leads with a few skills; the full table stays in the brief
STRICT_SKILL_SHARE = 0.4   # outlook signal: skills in more than 40% of postings
LONG_OPEN_DAYS = 30        # outlook signal: postings older than this
# The long-open share is measured only among postings from the last 60 days (the default window), even after
# broadening widens the window to 120 days or no limit: a longer window holds more old postings by its length
# alone, which would make every broadened search look "long time-to-hire".
LONG_OPEN_WINDOW_DAYS = DEFAULT_MAX_DAYS_OLD
RECENT_DAYS = 14           # demand stat: share posted in the last 14 days

# --- Hiring outlook (section 7.5; the label is decided by code, never by the LLM) ---
# Each threshold turns one phrase of the client's label definitions into a measurable test.
# They are judgement calls (there is no time-to-hire data to tune them on), kept here so they are easy to defend.
HIGH_DEMAND_POSTINGS = 50     # "high demand": 50+ relevant postings, the same bar as High confidence
VERY_HIGH_DEMAND_ADS = 1000   # "high demand": Adzuna lists 1,000+ matching ads for the main search
FRESH_DEMAND_SHARE = 0.5      # demand is current: half or more posted in the last 14 days (needs 15+ postings)
MANY_EMPLOYERS = 10           # "many employers chasing": 10+ different employers ...
SPREAD_TOP5_SHARE = 0.5       # ... and the top 5 hold at most half of the postings
LONG_OPEN_SHARE = 0.4         # "long time-to-hire": 40%+ of postings open longer than 30 days
STRICT_SKILLS_MIN = 3         # "scarce talent" (weak proxy): 3+ skills each asked for in over 40% of postings

# --- Web UI when deployed (APP_PASSWORD set) ---
MAX_RUNS_PER_SESSION = 3  # each run costs about 15 LLM calls and a few Adzuna calls

# --- Adzuna HTTP (section 6.2) ---
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE = 50  # largest page the API serves (verified in M1, see docs/adzuna_notes.md)
ADZUNA_MAX_ATTEMPTS = 3
ADZUNA_TIMEOUT_SECONDS = 15.0
# The key may have a tiny quota (section 6.3), so raw responses are cached on disk.
ADZUNA_CACHE_DIR = ".cache/adzuna"
DEFAULT_MAX_ADZUNA_CALLS_PER_RUN = 12
# Verified in M1: the exact list Adzuna returns in its UNSUPPORTED_COUNTRY error (fixtures/error_bad_country.json).
SUPPORTED_COUNTRIES = frozenset({
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
})

# Country names for prompts, so the model can map a place to a code. Same keys as SUPPORTED_COUNTRIES.
COUNTRY_NAMES = {
    "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil", "ca": "Canada",
    "ch": "Switzerland", "de": "Germany", "es": "Spain", "fr": "France", "gb": "United Kingdom",
    "in": "India", "it": "Italy", "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand",
    "pl": "Poland", "sg": "Singapore", "us": "United States", "za": "South Africa",
}

# --- LLM calls (section 2.1, free-tier friendly) ---
LLM_MAX_ATTEMPTS = 4

# Which API key each LangChain provider needs. Lets us fail fast at startup
# instead of failing on the first LLM call minutes into a run.
PROVIDER_KEY_VARS = {
    "google_genai": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class ConfigError(Exception):
    """Raised when required settings are missing or invalid. The message is user-facing."""


@dataclass(frozen=True)
class Settings:
    """Values read from the environment. Secrets are kept out of repr so they never get printed."""

    adzuna_app_id: str
    adzuna_app_key: str
    llm_model: str
    llm_fallback_model: str | None
    llm_min_interval_seconds: float
    adzuna_cache: bool
    max_adzuna_calls_per_run: int

    def __repr__(self) -> str:
        return f"Settings(llm_model={self.llm_model!r}, adzuna_app_id=***, adzuna_app_key=***)"


def _required(env: Mapping[str, str], name: str) -> str:
    value = (env.get(name) or "").strip()
    if not value:
        raise ConfigError(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value


def _provider_of(model: str) -> str:
    """'google_genai:gemini-x' -> 'google_genai'. The provider prefix is required so nothing is guessed."""
    provider, sep, name = model.partition(":")
    if not sep or not provider or not name:
        raise ConfigError(
            f"LLM_MODEL must look like 'provider:model' (e.g. google_genai:gemini-3.5-flash-lite), got {model!r}."
        )
    return provider


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read and check all settings. Pass `env` in tests; by default reads .env and os.environ."""
    if env is None:
        load_dotenv()
        env = os.environ

    app_id = _required(env, "ADZUNA_APP_ID")
    app_key = _required(env, "ADZUNA_APP_KEY")
    model = _required(env, "LLM_MODEL")

    provider = _provider_of(model)
    key_var = PROVIDER_KEY_VARS.get(provider)
    if key_var:  # unknown providers are allowed; LangChain reports their own key errors
        _required(env, key_var)

    raw_interval = (env.get("LLM_MIN_INTERVAL_SECONDS") or "0").strip()
    try:
        interval = float(raw_interval)
    except ValueError:
        raise ConfigError(f"LLM_MIN_INTERVAL_SECONDS must be a number, got {raw_interval!r}.") from None
    if interval < 0:
        raise ConfigError("LLM_MIN_INTERVAL_SECONDS must be 0 or more.")

    fallback = (env.get("LLM_FALLBACK_MODEL") or "").strip() or None
    if fallback:
        fallback_key = PROVIDER_KEY_VARS.get(_provider_of(fallback))
        if fallback_key:  # a fallback that cannot authenticate would fail exactly when it is needed
            _required(env, fallback_key)

    return Settings(
        adzuna_app_id=app_id,
        adzuna_app_key=app_key,
        llm_model=model,
        llm_fallback_model=fallback,
        llm_min_interval_seconds=interval,
        adzuna_cache=_cache_flag(env),
        max_adzuna_calls_per_run=_call_cap(env),
    )


def _cache_flag(env: Mapping[str, str]) -> bool:
    """ADZUNA_CACHE defaults to on: every live Adzuna call is expensive (section 6.3)."""
    raw = (env.get("ADZUNA_CACHE") or "1").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"ADZUNA_CACHE must be 1 or 0, got {raw!r}.")


def _call_cap(env: Mapping[str, str]) -> int:
    raw = (env.get("MAX_ADZUNA_CALLS_PER_RUN") or str(DEFAULT_MAX_ADZUNA_CALLS_PER_RUN)).strip()
    try:
        cap = int(raw)
    except ValueError:
        raise ConfigError(f"MAX_ADZUNA_CALLS_PER_RUN must be a whole number, got {raw!r}.") from None
    if cap < 1:
        raise ConfigError("MAX_ADZUNA_CALLS_PER_RUN must be at least 1.")
    return cap
