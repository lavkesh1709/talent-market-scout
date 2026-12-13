"""CLI entry point.

Usage:  python run.py "Data Analyst, Bangalore"     (or run without arguments to be asked)

How pause and resume work (DESIGN.md 9): every run gets one thread_id. When the graph
reaches ask_user it pauses and `invoke` returns a result containing "__interrupt__".
We print the questions, read the answers, and call invoke(Command(resume=answers))
with the SAME thread_id, so the checkpointer continues exactly where it stopped.
"""

import sys
import uuid
from collections.abc import Callable

from langgraph.types import Command

from talent_scout.config import ConfigError, load_settings
from talent_scout.graph import build_graph
from talent_scout.llm import LLMError, LLMGateway, set_gateway
from talent_scout.tools.adzuna_tool import calls_used as adzuna_calls_used
from talent_scout.tools.adzuna_tool import close_client


def read_line(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:  # piped input ran out: treat as an empty answer
        return ""


def ask(questions: list[str], round_no: int) -> list[str]:
    print(f"\nI need a bit more detail (round {round_no}):")
    answers = []
    for i, question in enumerate(questions, start=1):
        print(f"  {i}. {question}")
        answers.append(read_line("     > "))
    return answers


def run(raw_request: str, answer: Callable[[list[str], int], list[str] | str] = ask) -> dict:
    """Run one request to the end. `answer` replies to each pause (the CLI asks the user; the run matrix scripts it)."""
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"raw_request": raw_request}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        answers = answer(payload["questions"], payload["round"])
        result = graph.invoke(Command(resume=answers), config)  # same thread_id: resume, not restart
    return result


def print_summary(result: dict, llm_calls: int) -> None:
    request = result.get("request")
    if result.get("markdown"):
        print("\n" + result["markdown"])  # the same Markdown saved as outputs/<thread_id>/brief.md
    print("\n=== Result ===")
    if request is not None:
        print(f"Role: {request.role} | Location: {request.location_text} ({request.location_scope}, {request.country_code})")
        print(f"Seniority: {request.seniority} | Work mode: {request.work_mode}")
    for qa in result.get("clarifications", []):
        print(f"Asked: {qa.question}\n  Answer: {qa.answer or '(no answer)'}")
    for assumption in result.get("assumptions", []):
        print(f"Assumption: {assumption}")
    plan = result.get("search_plan")
    if plan is not None:
        print(f"Search plan: {plan.title_variants} | where='{plan.where}' | {plan.country_code} | "
              f"last {plan.max_days_old} days | target {plan.target_postings}")
        counts = result.get("counts", {})
        print(f"Postings: {counts.get('found', 0)} found, {counts.get('unique', 0)} unique, "
              f"{counts.get('relevant', 0)} relevant")
    for step in result.get("broaden_log", []):
        print(f"Broadened: {step}")
    brief = result.get("final_brief")
    if brief is not None:
        attempts = f" after {result['attempts']} attempt(s)" if result.get("attempts") else ""
        print(f"Brief status: {brief.status}{attempts}")
    for error in result.get("errors", []):
        print(f"Note: {error}")
    print(f"LLM calls used: {llm_calls}")
    print(f"Adzuna calls used: {adzuna_calls_used()}")


def main(argv: list[str]) -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        # Fail fast with one clear line, not a stack trace (edge case 24).
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    raw_request = " ".join(argv).strip() or read_line("Hiring request (role and location): ").strip()
    if not raw_request:
        print("Please describe the role and location, e.g. \"Data Analyst, Bangalore\".", file=sys.stderr)
        return 1

    gateway = LLMGateway(settings.llm_model, settings.llm_min_interval_seconds)
    set_gateway(gateway)
    try:
        result = run(raw_request)
    except LLMError as exc:
        print(f"\nStopped: {exc}", file=sys.stderr)
        print(f"LLM calls used: {gateway.calls}", file=sys.stderr)
        print(f"Adzuna calls used: {adzuna_calls_used()}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    print_summary(result, gateway.calls)
    close_client()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
