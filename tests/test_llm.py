"""LLM gateway: retries, quota message, throttle, counter. Fake model, no network."""

import pytest
from langchain_core.exceptions import ModelAPIError, ModelAuthenticationError, ModelRateLimitError
from tenacity import wait_none

from fakes import intake_result
from talent_scout.llm import QUOTA_MESSAGE, LLMError, LLMGateway
from talent_scout.models import IntakeResult


class FakeRunnable:
    def __init__(self, outcomes: list) -> None:
        self.outcomes = outcomes

    def invoke(self, messages: list) -> object:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeModel:
    def __init__(self, outcomes: list) -> None:
        self.runnable = FakeRunnable(outcomes)

    def with_structured_output(self, schema: type) -> FakeRunnable:
        return self.runnable


def gateway(outcomes: list, **kwargs: object) -> LLMGateway:
    return LLMGateway("google_genai:test", model=FakeModel(outcomes), wait=wait_none(), **kwargs)  # type: ignore[arg-type]


def test_success_counts_one_call() -> None:
    gw = gateway([intake_result()])
    assert isinstance(gw.call_structured(IntakeResult, []), IntakeResult)
    assert gw.calls == 1


def test_rate_limit_is_retried_then_succeeds() -> None:
    gw = gateway([ModelRateLimitError("429"), ModelAPIError("503"), intake_result()])
    gw.call_structured(IntakeResult, [])
    assert gw.calls == 3


def test_persistent_rate_limit_gives_the_quota_message() -> None:
    gw = gateway([ModelRateLimitError("429")] * 4)
    with pytest.raises(LLMError, match=QUOTA_MESSAGE):
        gw.call_structured(IntakeResult, [])
    assert gw.calls == 4


def test_auth_errors_are_not_retried() -> None:
    gw = gateway([ModelAuthenticationError("bad key")])
    with pytest.raises(LLMError, match="check LLM_MODEL and its API key"):
        gw.call_structured(IntakeResult, [])
    assert gw.calls == 1


def test_unparseable_output_becomes_llm_error() -> None:
    gw = gateway([None])
    with pytest.raises(LLMError, match="valid IntakeResult"):
        gw.call_structured(IntakeResult, [])


def test_unexpected_exception_becomes_llm_error() -> None:
    gw = gateway([ValueError("weird")])
    with pytest.raises(LLMError, match="ValueError"):
        gw.call_structured(IntakeResult, [])


def test_min_interval_spaces_out_calls() -> None:
    slept: list[float] = []
    gw = gateway([intake_result(), intake_result()], min_interval_seconds=6, sleep=slept.append)
    gw.call_structured(IntakeResult, [])
    gw.call_structured(IntakeResult, [])
    assert len(slept) == 1 and 5.0 < slept[0] <= 6.0


def test_gemini_model_is_built_with_temperature_zero_and_no_inner_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-construction-only")
    model = LLMGateway("google_genai:gemini-3.5-flash-lite").model  # building makes no request
    assert model.temperature == 0
    assert model.max_retries == 1  # Google SDK: 1 means "no retries"; ours is the only retry layer


def test_temperature_filter_matches_only_the_real_gemini_warning() -> None:
    import re

    from talent_scout.llm import TEMPERATURE_WARNING

    real = ("Model 'gemini-3.5-flash-lite' uses fixed sampling defaults; "
            "the sampling parameter(s) temperature will be ignored.")
    assert re.match(TEMPERATURE_WARNING, real)
    assert not re.match(TEMPERATURE_WARNING, "temperature must be in the range [0.0, 2.0]")
