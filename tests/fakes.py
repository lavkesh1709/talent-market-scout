"""Test doubles for the LLM gateway, so graph tests run without any LLM call."""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from talent_scout.models import HiringRequest, IntakeResult


class FakeGateway:
    """Returns scripted outputs in order and records every prompt it received."""

    def __init__(self, outputs: list[BaseModel | Callable[[list], BaseModel]]) -> None:
        self.outputs = list(outputs)
        self.prompts: list[list[Any]] = []
        self.calls = 0

    def call_structured(self, schema: type[BaseModel], messages: list) -> BaseModel:
        self.calls += 1
        self.prompts.append(messages)
        output = self.outputs.pop(0)
        return output(messages) if callable(output) else output


def intake_result(
    role: str | None = "Data Analyst",
    location: str | None = "Bangalore",
    country: str | None = "in",
    clear: bool = True,
    questions: list[str] | None = None,
    assumptions: list[str] | None = None,
    scope: str = "city",
) -> IntakeResult:
    return IntakeResult(
        request=HiringRequest(role=role, role_family_clear=clear, location_text=location,
                              location_scope=scope, country_code=country),
        is_clear=clear,
        questions=questions or [],
        assumptions=assumptions or [],
    )
