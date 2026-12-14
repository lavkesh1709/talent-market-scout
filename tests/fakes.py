"""Test doubles: a scripted LLM gateway and an Adzuna client that replays fixtures."""

import json
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel
from tenacity import wait_none

from conftest import load_fixture
from talent_scout.llm import LLMError
from talent_scout.models import (
    BatchSkills,
    BriefDraft,
    InsightDraft,
    HiringRequest,
    IntakeResult,
    PostingSkills,
    RelevanceResult,
    SearchPlan,
)
from talent_scout.tools.adzuna_client import AdzunaClient


class FakeGateway:
    """Scripted LLM. Intake outputs are given in order; plans and tool replies have defaults.

    `calls`/`prompts` record intake calls only (as the M3 tests expect);
    plan and tool calls are recorded separately.
    """

    def __init__(
        self,
        outputs: list[BaseModel | Callable[[list], BaseModel]],
        plan: SearchPlan | None = None,
        tool_replies: list[AIMessage] | None = None,
        relevance: Callable[[str], bool] | Exception | None = None,
        skills: Callable[[str], list[str]] | None = None,
        skill_failures: int = 0,
        drafts: list[BriefDraft] | None = None,
    ) -> None:
        self.outputs = list(outputs)
        self.plan = plan or SearchPlan(title_variants=["data analyst"], where="Bangalore", country_code="in")
        self.tool_replies = list(tool_replies or [])
        self.prompts: list[list[Any]] = []
        self.calls = 0
        self.fallback_name: str | None = None
        self.fallback_uses = 0
        self.plan_calls = 0
        self.tool_prompts: list[list[BaseMessage]] = []
        # relevance: a predicate on each title (default: every title is relevant), or an exception to raise
        self.relevance = relevance
        self.relevance_calls = 0
        # skills: posting text -> skills found (default: none).
        # skill_failures: the first N calls for batch 1 (the batch holding posting "j0") raise LLMError.
        # Tied to one batch, not to "the first calls", because batches run in parallel (Send) and
        # their order is not fixed.
        self.skills = skills or (lambda text: [])
        self.skill_failures = skill_failures
        self.skill_calls = 0
        self._batch1_calls = 0
        self._lock = threading.Lock()
        # drafts: scripted BriefDrafts in order; when they run out, a valid draft built from the input
        self.drafts = list(drafts or [])
        self.brief_prompts: list[list[BaseMessage]] = []

    def call_structured(self, schema: type[BaseModel], messages: list) -> BaseModel:
        if schema is SearchPlan:
            self.plan_calls += 1
            return self.plan
        if schema is BatchSkills:
            with self._lock:
                self.skill_calls += 1
                if "id: j0 |" in messages[-1].content:
                    self._batch1_calls += 1
                    if self._batch1_calls <= self.skill_failures:
                        raise LLMError("The model did not return a valid BatchSkills.")
            postings = re.findall(r"^id: (\S+) \| title: .*\ntext: (.*)$", messages[-1].content, flags=re.M)
            return BatchSkills(postings=[PostingSkills(job_id=i, skills=self.skills(text)) for i, text in postings])
        if schema is BriefDraft:
            self.brief_prompts.append(messages)
            return self.drafts.pop(0) if self.drafts else good_draft(brief_data(messages))
        if schema is RelevanceResult:
            self.relevance_calls += 1
            if isinstance(self.relevance, Exception):
                raise self.relevance
            keep = self.relevance or (lambda title: True)
            numbered = re.findall(r"^(\d+)\. (.*)$", messages[-1].content, flags=re.M)
            return RelevanceResult(relevant_ids=[n for n, title in numbered if keep(title)])
        self.calls += 1
        self.prompts.append(messages)
        output = self.outputs.pop(0)
        return output(messages) if callable(output) else output

    def call_with_tools(self, tools: list, messages: list[BaseMessage]) -> AIMessage:
        self.tool_prompts.append(messages)
        if self.tool_replies:
            return self.tool_replies.pop(0)
        return AIMessage("Done searching.")  # no tool call: the fetch loop ends


def tool_call(what: str, page: int = 1, country: str = "in", where: str = "Bangalore", call_id: str = "c1",
              max_days_old: int | None = 30) -> AIMessage:
    """An AI message asking for one search_jobs call."""
    args = {"what": what, "where": where, "country": country, "page": page, "max_days_old": max_days_old}
    return AIMessage("", tool_calls=[{"name": "search_jobs", "args": args, "id": call_id, "type": "tool_call"}])


def fixture_client(tmp_path: Path, max_calls: int = 12) -> tuple[AdzunaClient, list[httpx.Request]]:
    """Real AdzunaClient whose HTTP layer serves saved fixtures: page 1 and 2 of the Bangalore search,
    and the zero-results page for anything else."""
    pages = {1: load_fixture("in_data_analyst_bangalore_p1")["body"], 2: load_fixture("in_data_analyst_bangalore_p2")["body"]}
    empty = load_fixture("gb_zero_results")["body"]
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        page = int(request.url.path.rsplit("/", 1)[-1])
        is_main = request.url.params.get("what") == "data analyst"
        return httpx.Response(200, json=pages.get(page, empty) if is_main else empty)

    client = AdzunaClient("id", "key", cache_dir=tmp_path / "cache", max_calls=max_calls,
                          http=httpx.Client(transport=httpx.MockTransport(handler)), wait=wait_none())
    return client, sent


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


def brief_data(messages: list[BaseMessage]) -> dict:
    """The JSON between the DATA markers of the synthesize_brief prompt."""
    return json.loads(re.search(r"<<<DATA\n(.*)\nDATA>>>", messages[-1].content, flags=re.S).group(1))


def good_draft(data: dict) -> BriefDraft:
    """A draft that passes every validator check, using only numbers from the input."""
    posts, salary = data["postings"], data["salary"]
    widened = any("widened location" in s for s in data["search"]["broadening_steps"])
    summary = f"We found {posts['relevant']} relevant postings for this role."
    summary += " The search was widened to the whole country." if widened else " Demand is steady."
    if salary["median"] is None:
        pay = "Pay is rarely disclosed in these postings."
    else:  # a specific pay finding states the median and the middle 50% (validator rule 7b)
        pay = (f"The median disclosed salary is {salary['median']:,} {salary['currency']} a year, middle 50% "
               f"{salary['p25']:,} to {salary['p75']:,}.")
        if salary["n_disclosed"] < 10:
            pay += " Pay is rarely disclosed in these postings."
    return BriefDraft(
        summary=summary,
        insights=[
            InsightDraft(statement=f"There are {posts['relevant']} relevant postings.", metric_ref="volume"),
            InsightDraft(statement=pay, metric_ref="salary"),
            InsightDraft(statement="Few skills are named in the short snippets.", metric_ref="skills"),
        ],
        recommended_job_title=data["top_titles"][0]["title"] if data["top_titles"] else "Data Analyst",
        outlook_reason="Demand is moderate, based on posting data only.",
    )
