"""Single gateway for every LLM call (DESIGN.md 2.1).

Why one gateway: free-tier quotas are small, so every call goes through the same
throttle (minimum interval), the same retry policy, and the same per-run counter.
The model is chosen by LLM_MODEL ("provider:model"); nothing here is provider-specific
except how to turn off the provider's own retries, so there is exactly one retry layer.

Extra B (DESIGN.md 8): a structured answer that does not fit the schema is retried once with
the problem fed back; if the primary model still fails, or the provider gives up, the optional
LLM_FALLBACK_MODEL answers the same request instead.
"""

import re
import threading
import time
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter
from tenacity.wait import wait_base

from talent_scout import config

# Gemini 3+ models use fixed sampling and ignore temperature; langchain-google-genai warns
# about it on every call ("...the sampling parameter(s) temperature will be ignored.").
# We still pass temperature=0 so other providers stay deterministic, and hide only that
# one warning. See README "LLM notes".
TEMPERATURE_WARNING = r".*sampling parameter\(s\) temperature will be ignored"
warnings.filterwarnings("ignore", message=TEMPERATURE_WARNING, category=UserWarning)

QUOTA_MESSAGE = "LLM quota exhausted; try later or switch LLM_MODEL"

# Errors where another attempt can succeed: rate limits, 5xx, network, timeouts.
TRANSIENT_ERRORS = (ModelRateLimitError, ModelAPIError, ModelConnectionError, ModelTimeoutError)
# Errors that need the user to fix something.
SETUP_ERRORS = (ModelAuthenticationError, ModelPermissionDeniedError, ModelNotFoundError)

# Our retry loop is the only one: switch off each provider's built-in retries.
# (Google's SDK treats 0 as "use the default", so 1 means "no retries" there.)
_NO_PROVIDER_RETRIES = {"google_genai": {"max_retries": 1}, "openai": {"max_retries": 0}, "anthropic": {"max_retries": 0}}

T = TypeVar("T", bound=BaseModel)

# Sent after a malformed structured answer, so the second try knows what was wrong.
MALFORMED_RETRY = ("Your previous answer could not be read as {schema}: {problem}\n"
                   "Answer again, following the {schema} format exactly.")


class LLMError(Exception):
    """An LLM call failed for good. The message is user-facing."""


class LLMSetupError(LLMError):
    """Bad key, unknown model or no permission: retrying this model in the same run cannot help."""


class LLMDailyQuotaError(LLMError):
    """The model's daily request limit is used up: it resets in hours, so retrying in seconds cannot help."""


def is_daily_quota(exc: BaseException) -> bool:
    """Gemini names the exhausted limit in the 429, e.g. 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'.
    Seen live after a day of testing; a per-minute 429 does not contain 'PerDay' and is still retried."""
    return isinstance(exc, ModelRateLimitError) and "PerDay" in str(exc)


def daily_quota_message(exc: BaseException) -> str:
    """The quota message plus, when the provider says it, roughly when the limit resets."""
    delay = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)s", str(exc))
    hours = f" (resets in about {max(1, round(int(delay.group(1)) / 3600))} h)" if delay else ""
    return f"LLM daily quota exhausted{hours}; try later, or set LLM_FALLBACK_MODEL to another model"


def should_retry(exc: BaseException) -> bool:
    return isinstance(exc, TRANSIENT_ERRORS) and not is_daily_quota(exc)


def unavailable_message(exc: Exception) -> str:
    """Say why the provider failed: the HTTP status, and for a 503 what it means (live: Gemini answered
    "This model is currently experiencing high demand" for minutes at a time)."""
    code = getattr(exc, "code", None)
    status = f", HTTP {code}" if isinstance(code, int) else ""
    hint = " The model is overloaded; try again later or switch to another model." if code == 503 else ""
    return f"LLM provider unavailable after {config.LLM_MAX_ATTEMPTS} attempts ({type(exc).__name__}{status}).{hint}"


class LLMGateway:
    """Holds the model, the throttle clock and the call counter for one run."""

    def __init__(
        self,
        model_name: str,
        min_interval_seconds: float = 0.0,
        model: BaseChatModel | None = None,
        wait: wait_base | None = None,
        sleep: Callable[[float], None] = time.sleep,
        fallback_name: str | None = None,
        fallback_model: BaseChatModel | None = None,
    ) -> None:
        self.model_name = model_name
        self.min_interval_seconds = min_interval_seconds
        self.calls = 0  # requests sent to the provider, retries included (each one spends quota)
        self.fallback_name = fallback_name
        self.fallback_uses = 0  # requests answered by the fallback model, for run notes
        self._primary_broken = False  # set after a setup error, so later calls skip the primary
        self._model = model  # tests inject fake models
        self._fallback_model = fallback_model
        self._wait = wait or wait_exponential_jitter(initial=5, max=40)
        self._sleep = sleep
        self._last_call_at: float | None = None
        # Skill batches run in parallel (Send), so the throttle clock and the counters are shared
        # between threads. The lock spaces out request starts; requests themselves still overlap.
        self._lock = threading.Lock()

    @property
    def model(self) -> BaseChatModel:
        if self._model is None:
            self._model = build_model(self.model_name)
        return self._model

    @property
    def fallback_model(self) -> BaseChatModel:
        if self._fallback_model is None:
            assert self.fallback_name is not None
            self._fallback_model = build_model(self.fallback_name)
        return self._fallback_model

    def call_structured(self, schema: type[T], messages: list[BaseMessage]) -> T:
        """One structured answer: a validated `schema` instance, or LLMError."""
        return self._with_fallback(lambda model: self._structured(model, schema, messages))

    def call_with_tools(self, tools: list[Any], messages: list[BaseMessage]) -> BaseMessage:
        """One tool-calling call (used by agent_fetch). Never combined with structured output."""
        return self._with_fallback(lambda model: self._invoke(lambda: model.bind_tools(tools).invoke(messages)))

    # ---- Extra B: malformed-output retry and fallback model ----

    def _with_fallback(self, call: Callable[[BaseChatModel], Any]) -> Any:
        if not self._primary_broken:
            try:
                return call(self.model)
            except LLMError as exc:
                if not self.fallback_name:
                    raise
                # Errors that will not clear up during this run: skip the main model from now on.
                self._primary_broken = isinstance(exc, (LLMSetupError, LLMDailyQuotaError))
                note = " It is used for the rest of the run." if self._primary_broken else ""
                print(f"   LLM: {str(exc).rstrip('.')}. Trying the fallback model {self.fallback_name}.{note}")
        with self._lock:
            self.fallback_uses += 1
        return call(self.fallback_model)

    def _structured(self, model: BaseChatModel, schema: type[T], messages: list[BaseMessage]) -> T:
        # include_raw: a reply that does not fit the schema comes back as `parsing_error`
        # instead of an exception, so we can tell the model what was wrong and ask once more.
        runnable = model.with_structured_output(schema, include_raw=True)
        problem = ""
        for attempt in (1, 2):
            retry = [HumanMessage(MALFORMED_RETRY.format(schema=schema.__name__, problem=problem))] if attempt == 2 else []
            reply = self._invoke(lambda: runnable.invoke(messages + retry))
            parsed = reply.get("parsed") if isinstance(reply, dict) else None
            if isinstance(parsed, schema):
                return parsed
            error = reply.get("parsing_error") if isinstance(reply, dict) else None
            problem = str(error)[:300] if error else "the reply did not contain a structured answer."
        raise LLMError(f"The model did not return a valid {schema.__name__} ({problem[:120]}).")

    # ---- throttle, retry, count ----

    def _invoke(self, send: Callable[[], Any]) -> Any:
        retrying = Retrying(
            stop=stop_after_attempt(config.LLM_MAX_ATTEMPTS),
            wait=self._wait,
            retry=retry_if_exception(should_retry),  # a daily limit is not retried (see is_daily_quota)
            reraise=True,
        )
        try:
            return retrying(self._send_once, send)
        except ModelRateLimitError as exc:
            if is_daily_quota(exc):
                raise LLMDailyQuotaError(daily_quota_message(exc)) from None
            raise LLMError(QUOTA_MESSAGE) from None
        except TRANSIENT_ERRORS as exc:
            raise LLMError(unavailable_message(exc)) from None
        except SETUP_ERRORS as exc:
            raise LLMSetupError(f"LLM setup problem ({type(exc).__name__}): check LLM_MODEL and its API key.") from None
        except LLMError:
            raise
        except Exception as exc:  # malformed output, invalid request, provider quirks
            raise LLMError(f"LLM call failed ({type(exc).__name__}): {str(exc)[:200]}") from None

    def _send_once(self, send: Callable[[], Any]) -> Any:
        with self._lock:
            self._throttle()
            self.calls += 1
        return send()

    def _throttle(self) -> None:
        # Keep at least min_interval_seconds between requests (free tiers limit requests per minute).
        now = time.monotonic()
        if self._last_call_at is not None and self.min_interval_seconds > 0:
            remaining = self.min_interval_seconds - (now - self._last_call_at)
            if remaining > 0:
                self._sleep(remaining)
        self._last_call_at = time.monotonic()


def build_model(name: str) -> BaseChatModel:
    provider = name.split(":", 1)[0]
    return init_chat_model(name, temperature=0, **_NO_PROVIDER_RETRIES.get(provider, {}))


def gateway_from_settings(settings: config.Settings) -> "LLMGateway":
    return LLMGateway(settings.llm_model, settings.llm_min_interval_seconds, fallback_name=settings.llm_fallback_model)


# One gateway per process run; run.py sets it up from settings, tests replace it.
_gateway: LLMGateway | None = None


def set_gateway(gateway: LLMGateway | None) -> None:
    global _gateway
    _gateway = gateway


def get_gateway() -> LLMGateway:
    if _gateway is None:
        settings = config.load_settings()
        set_gateway(gateway_from_settings(settings))
    assert _gateway is not None
    return _gateway
