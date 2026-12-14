"""LLM gateway: retries, quota message, throttle, counter. Fake model, no network."""

import pytest
from langchain_core.exceptions import ModelAPIError, ModelAuthenticationError, ModelRateLimitError
from tenacity import wait_none

from fakes import intake_result
from talent_scout.llm import QUOTA_MESSAGE, LLMError, LLMGateway
from talent_scout.models import IntakeResult


class FakeRunnable:
    """Replies like with_structured_output(..., include_raw=True): a model instance becomes `parsed`,
    a string becomes a `parsing_error`, None means no structured answer at all."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = outcomes
        self.seen: list[list] = []

    def invoke(self, messages: list) -> object:
        self.seen.append(messages)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, str):
            return {"raw": None, "parsed": None, "parsing_error": ValueError(outcome)}
        return {"raw": None, "parsed": outcome, "parsing_error": None}


class FakeModel:
    def __init__(self, outcomes: list) -> None:
        self.runnable = FakeRunnable(outcomes)

    def with_structured_output(self, schema: type, include_raw: bool = False) -> FakeRunnable:
        assert include_raw  # the gateway needs parsing errors back, not exceptions
        return self.runnable


def gateway(outcomes: list, fallback: list | None = None, **kwargs: object) -> LLMGateway:
    extra = {"fallback_name": "openai:backup", "fallback_model": FakeModel(fallback)} if fallback is not None else {}
    return LLMGateway("google_genai:test", model=FakeModel(outcomes), wait=wait_none(), **extra, **kwargs)  # type: ignore[arg-type]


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


def test_unparseable_output_becomes_llm_error_after_one_retry() -> None:
    gw = gateway([None, None])
    with pytest.raises(LLMError, match="valid IntakeResult"):
        gw.call_structured(IntakeResult, [])
    assert gw.calls == 2


# ---------- Extra B: malformed output is retried once with the error, then the fallback model answers ----------


def test_malformed_output_is_retried_once_with_the_problem_fed_back() -> None:
    gw = gateway(["questions: field required", intake_result()])
    assert isinstance(gw.call_structured(IntakeResult, []), IntakeResult)
    retry_prompt = gw.model.runnable.seen[1][-1].content  # type: ignore[attr-defined]
    assert "could not be read as IntakeResult: questions: field required" in retry_prompt
    assert gw.calls == 2 and gw.fallback_uses == 0


def test_fallback_model_answers_after_two_malformed_replies() -> None:
    gw = gateway(["bad", "still bad"], fallback=[intake_result(role="Nurse")])
    assert gw.call_structured(IntakeResult, []).request.role == "Nurse"
    assert gw.fallback_uses == 1 and gw.calls == 3


def test_fallback_model_answers_when_the_provider_gives_up() -> None:
    # Edge case 23: provider errors are retried; then the fallback model is tried.
    gw = gateway([ModelRateLimitError("429")] * 4, fallback=[intake_result()])
    gw.call_structured(IntakeResult, [])
    assert gw.fallback_uses == 1 and gw.calls == 5


def test_without_a_fallback_the_error_is_clear() -> None:
    gw = gateway(["bad", "bad"])
    with pytest.raises(LLMError, match="valid IntakeResult"):
        gw.call_structured(IntakeResult, [])
    assert gw.fallback_uses == 0


def test_when_the_fallback_also_fails_the_error_is_still_clear() -> None:
    gw = gateway(["bad", "bad"], fallback=["bad", "bad"])
    with pytest.raises(LLMError, match="valid IntakeResult"):
        gw.call_structured(IntakeResult, [])
    assert gw.calls == 4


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


def test_after_a_setup_error_the_primary_model_is_skipped_for_the_rest_of_the_run() -> None:
    gw = gateway([ModelAuthenticationError("bad key")], fallback=[intake_result(), intake_result()])
    gw.call_structured(IntakeResult, [])
    gw.call_structured(IntakeResult, [])  # goes straight to the fallback: the primary's outcomes list is empty
    assert gw.fallback_uses == 2 and gw.calls == 3


def test_after_a_transient_failure_the_primary_model_is_tried_again() -> None:
    gw = gateway([ModelRateLimitError("429")] * 4 + [intake_result()], fallback=[intake_result()])
    gw.call_structured(IntakeResult, [])
    gw.call_structured(IntakeResult, [])  # quota can come back, so the primary gets the next call
    assert gw.fallback_uses == 1 and gw.calls == 6


# ---------- a daily quota is not retried, and the fallback takes over for the rest of the run ----------

# Shape of the real Gemini 429 seen after a day of live testing (500 requests per day per model).
DAILY_429 = ("429 RESOURCE_EXHAUSTED. {'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_"
             "requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaValue': '500', "
             "'retryDelay': '7708s'}")


def test_a_daily_quota_is_not_retried_and_says_when_it_resets() -> None:
    gw = gateway([ModelRateLimitError(DAILY_429)])
    with pytest.raises(LLMError, match=r"daily quota exhausted \(resets in about 2 h\)"):
        gw.call_structured(IntakeResult, [])
    assert gw.calls == 1  # no pointless retries


def test_a_per_minute_limit_is_still_retried() -> None:
    gw = gateway([ModelRateLimitError("429 GenerateRequestsPerMinutePerProjectPerModel"), intake_result()])
    gw.call_structured(IntakeResult, [])
    assert gw.calls == 2


def test_after_a_daily_quota_the_fallback_answers_every_later_call() -> None:
    gw = gateway([ModelRateLimitError(DAILY_429)], fallback=[intake_result(), intake_result(), intake_result()])
    for _ in range(3):
        gw.call_structured(IntakeResult, [])
    assert gw.calls == 4 and gw.fallback_uses == 3  # the main model was tried once, then skipped


def test_the_call_counter_is_exact_when_batches_call_in_parallel() -> None:
    # Skill batches run as parallel Send branches, all through one gateway.
    import threading

    gateway = LLMGateway("fake:model", wait=wait_none())
    threads = [threading.Thread(target=lambda: [gateway._send_once(lambda: None) for _ in range(50)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert gateway.calls == 400


def test_an_overloaded_model_is_named_as_such() -> None:
    from talent_scout.llm import unavailable_message

    class GoogleAPIError(Exception):
        code = 503

    assert unavailable_message(GoogleAPIError()) == (
        "LLM provider unavailable after 4 attempts (GoogleAPIError, HTTP 503). "
        "The model is overloaded; try again later or switch to another model.")
    assert unavailable_message(TimeoutError()) == "LLM provider unavailable after 4 attempts (TimeoutError)."
