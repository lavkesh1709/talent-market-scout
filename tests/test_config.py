"""Config loading: fail fast with clear messages when settings are missing (edge case 24)."""

import pytest

from talent_scout.config import ConfigError, load_settings

VALID_ENV = {
    "ADZUNA_APP_ID": "id123",
    "ADZUNA_APP_KEY": "key456",
    "LLM_MODEL": "google_genai:gemini-3.5-flash-lite",
    "GOOGLE_API_KEY": "g-secret",
}


def env_with(**changes: str) -> dict[str, str]:
    env = dict(VALID_ENV)
    env.update(changes)
    return env


def test_valid_env_loads_with_defaults() -> None:
    s = load_settings(VALID_ENV)
    assert s.llm_model == "google_genai:gemini-3.5-flash-lite"
    assert s.llm_fallback_model is None
    assert s.llm_min_interval_seconds == 0.0


@pytest.mark.parametrize("name", ["ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LLM_MODEL", "GOOGLE_API_KEY"])
def test_missing_required_key_names_it(name: str) -> None:
    env = dict(VALID_ENV)
    del env[name]
    with pytest.raises(ConfigError, match=name):
        load_settings(env)


def test_blank_value_counts_as_missing() -> None:
    with pytest.raises(ConfigError, match="ADZUNA_APP_KEY"):
        load_settings(env_with(ADZUNA_APP_KEY="   "))


def test_model_without_provider_prefix_is_rejected() -> None:
    with pytest.raises(ConfigError, match="provider:model"):
        load_settings(env_with(LLM_MODEL="gemini-3.5-flash-lite"))


def test_provider_key_follows_llm_model() -> None:
    env = env_with(LLM_MODEL="anthropic:some-model")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        load_settings(env)
    env["ANTHROPIC_API_KEY"] = "a-secret"
    assert load_settings(env).llm_model == "anthropic:some-model"


def test_interval_must_be_a_non_negative_number() -> None:
    assert load_settings(env_with(LLM_MIN_INTERVAL_SECONDS="6")).llm_min_interval_seconds == 6.0
    with pytest.raises(ConfigError, match="LLM_MIN_INTERVAL_SECONDS"):
        load_settings(env_with(LLM_MIN_INTERVAL_SECONDS="fast"))
    with pytest.raises(ConfigError, match="LLM_MIN_INTERVAL_SECONDS"):
        load_settings(env_with(LLM_MIN_INTERVAL_SECONDS="-1"))


def test_adzuna_budget_defaults() -> None:
    s = load_settings(VALID_ENV)
    assert s.adzuna_cache is True
    assert s.max_adzuna_calls_per_run == 12


def test_adzuna_budget_settings_are_validated() -> None:
    s = load_settings(env_with(ADZUNA_CACHE="0", MAX_ADZUNA_CALLS_PER_RUN="4"))
    assert s.adzuna_cache is False
    assert s.max_adzuna_calls_per_run == 4
    with pytest.raises(ConfigError, match="ADZUNA_CACHE"):
        load_settings(env_with(ADZUNA_CACHE="maybe"))
    with pytest.raises(ConfigError, match="MAX_ADZUNA_CALLS_PER_RUN"):
        load_settings(env_with(MAX_ADZUNA_CALLS_PER_RUN="0"))
    with pytest.raises(ConfigError, match="MAX_ADZUNA_CALLS_PER_RUN"):
        load_settings(env_with(MAX_ADZUNA_CALLS_PER_RUN="lots"))


def test_repr_hides_secrets() -> None:
    text = repr(load_settings(VALID_ENV))
    for secret in ("id123", "key456", "g-secret"):
        assert secret not in text


def test_country_names_cover_exactly_the_supported_countries() -> None:
    from talent_scout.config import COUNTRY_NAMES, SUPPORTED_COUNTRIES

    assert set(COUNTRY_NAMES) == SUPPORTED_COUNTRIES


def test_fallback_model_needs_its_own_provider_key() -> None:
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        load_settings(env_with(LLM_FALLBACK_MODEL="openai:gpt-5-mini"))
    s = load_settings(env_with(LLM_FALLBACK_MODEL="openai:gpt-5-mini", OPENAI_API_KEY="o-secret"))
    assert s.llm_fallback_model == "openai:gpt-5-mini"
    # same provider as the main model: the key is already there
    assert load_settings(env_with(LLM_FALLBACK_MODEL="google_genai:gemini-3.5-flash")).llm_fallback_model
