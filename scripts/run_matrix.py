"""Run matrix (DESIGN.md section 13): varied live requests with scripted answers, one table of outcomes.

Usage:  python scripts/run_matrix.py            (all cases)
        python scripts/run_matrix.py 1 4 9      (only these case numbers)

Live calls: every case uses the real LLM and Adzuna (through the cache). Each case gets its own
Adzuna client, so MAX_ADZUNA_CALLS_PER_RUN applies per case. Never run this from tests.
A case passes when it finishes without crashing and its expectations hold. Results are printed
and saved to docs/run_matrix_results.md.
"""

import io
import sys
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `run` (run.py) imports when started from scripts/

from run import run  # noqa: E402
from talent_scout.config import load_settings  # noqa: E402
from talent_scout.nodes.approve import APPROVED  # noqa: E402
from talent_scout.llm import LLMError, gateway_from_settings, set_gateway  # noqa: E402
from talent_scout.tools import adzuna_tool  # noqa: E402

RESULTS_FILE = ROOT / "docs" / "run_matrix_results.md"


@dataclass
class Case:
    label: str
    request: str
    answers: list[str] = field(default_factory=list)  # one answer per pause, used in order
    expect_pause: bool | None = None  # None: either is fine
    expect_status: str | None = None  # "ok", "insufficient_data" or None: either is fine
    expect_warning: str = ""  # text that must appear in the brief's run-notes warnings
    expect_broaden: bool = False  # the search must have been broadened at least once


CASES = [
    Case("clear", "Data Analyst, Bangalore", expect_pause=False, expect_status="ok"),
    Case("ambiguous role", "Engineer, Texas", ["Software engineering, whole of Texas"], expect_pause=True),
    Case("ambiguous location", "Data Analyst, Springfield", ["Springfield, Illinois, USA"], expect_pause=True),
    Case("non-US city", "Registered Nurse, Manchester, UK", expect_status="ok"),
    Case("typo-heavy", "sr. dta analyst blr"),
    Case("one-word role", "Accountant", ["Toronto, Canada"], expect_pause=True),
    Case("niche role", "Clinical Data Manager, Pune"),
    Case("very generic role", "Manager, London", ["Product manager"], expect_pause=True),
    Case("unsupported country", "Data Analyst, Lagos", ["idk", "idk"], expect_pause=True,
         expect_status="insufficient_data"),
    Case("remote-only", "Python developer, remote", ["United States"], expect_pause=True),
    Case("non-English", "Datenanalyst, Berlin"),
    # Added for the full check: each targets one aspect of the assignment's edge-case list.
    Case("currency mismatch", "Data Analyst, Bangalore, salary in USD", expect_status="ok",
         expect_warning="no conversion is applied"),
    Case("seniority", "Senior Data Scientist, Bangalore", expect_status="ok"),
    Case("work mode", "Data Analyst, London, hybrid", expect_status="ok", expect_warning="cannot filter by work mode"),
    Case("hourly-paid role", "Warehouse Operative, Birmingham, UK", expect_status="ok"),
    Case("vague answers", "Engineer, Texas", ["not sure", "anything"], expect_pause=True),
    Case("very niche, broaden", "Underwater Welder, Pune", expect_broaden=True),
    Case("small town", "Data Analyst, Shimla"),
    Case("budget and experience", "Data Analyst, Bangalore, 1 year experience, 12 LPA CTC", expect_status="ok"),
]


@dataclass
class Outcome:
    case: Case
    status: str = "-"
    paused: bool = False
    questions: list[str] = field(default_factory=list)
    relevant: int = 0
    broaden: int = 0
    attempts: int = 0
    warnings: int = 0
    warning_text: str = ""
    outlook: str = "-"
    disclosed: int = 0
    llm_calls: int = 0
    adzuna_calls: int = 0
    seconds: float = 0.0
    error: str = ""

    @property
    def passed(self) -> bool:
        c = self.case
        return (not self.error
                and (c.expect_pause is None or c.expect_pause == self.paused)
                and (c.expect_status is None or c.expect_status == self.status)
                and (not c.expect_warning or c.expect_warning in self.warning_text)
                and (not c.expect_broaden or self.broaden > 0)
                # every ok brief has exactly one outlook (code-decided); a no-data brief has none
                and (self.status != "ok" or self.outlook != "-"))


def scripted(case: Case, outcome: Outcome):
    """Answer each pause from the case's script; an empty answer once the script runs out."""
    remaining = list(case.answers)

    def answer(questions: list[str], round_no: int) -> str:
        outcome.paused = True
        outcome.questions += questions
        return remaining.pop(0) if remaining else ""

    return answer


def run_case(case: Case, settings) -> Outcome:
    outcome = Outcome(case)
    gateway = gateway_from_settings(settings)
    set_gateway(gateway)
    adzuna_tool.close_client()  # fresh client: the call cap and counter start at 0 for each case
    log = io.StringIO()
    start = time.perf_counter()
    try:
        with redirect_stdout(log):  # node status lines are kept out of the table output
            result = run(case.request, scripted(case, outcome), review=lambda plan: APPROVED)  # approve plans as proposed
        brief = result.get("final_brief")
        outcome.status = brief.status if brief else "no brief"
        outcome.relevant = result.get("counts", {}).get("relevant", 0)
        outcome.broaden = result.get("broaden_count", 0)
        outcome.attempts = result.get("attempts", 0)
        outcome.warnings = len(brief.run_notes.warnings) if brief else 0
        outcome.warning_text = " ".join(brief.run_notes.warnings) if brief else ""
        if brief and brief.hiring_outlook:
            outcome.outlook = brief.hiring_outlook.label
        if brief and brief.stats:
            outcome.disclosed = brief.stats.salary.n_disclosed
    except LLMError as exc:  # a graceful, explained stop (e.g. quota) still counts as a failure here
        outcome.error = f"LLMError: {exc}"
    except Exception as exc:  # noqa: BLE001 - the matrix must report crashes, not stop on them
        outcome.error = f"CRASH {type(exc).__name__}: {exc}"
    outcome.seconds = time.perf_counter() - start
    outcome.llm_calls = gateway.calls
    outcome.adzuna_calls = adzuna_tool.calls_used()
    adzuna_tool.close_client()
    return outcome


def table(outcomes: list[Outcome]) -> str:
    rows = ["| # | Case | Request | Paused | Status | Relevant | Salaries | Outlook | Broaden | Brief attempts | Warnings | LLM | Adzuna | Time (s) | Result |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, o in enumerate(outcomes, 1):
        result = "PASS" if o.passed else f"FAIL {o.error}".strip()
        rows.append(f"| {n} | {o.case.label} | {o.case.request} | {'yes' if o.paused else 'no'} | {o.status} | "
                    f"{o.relevant} | {o.disclosed} | {o.outlook} | {o.broaden} | {o.attempts} | {o.warnings} | {o.llm_calls} | {o.adzuna_calls} | "
                    f"{o.seconds:.0f} | {result} |")
    return "\n".join(rows)


def questions_section(outcomes: list[Outcome]) -> str:
    lines = ["## Questions asked", ""]
    for o in outcomes:
        if o.questions:
            lines.append(f"- **{o.case.request}** (answers: {o.case.answers or 'none'})")
            lines += [f"  - {q}" for q in o.questions]
    return "\n".join(lines)


def warnings_section(outcomes: list[Outcome]) -> str:
    lines = ["## Warnings in the briefs", ""]
    for o in outcomes:
        if o.warning_text:
            lines.append(f"- **{o.case.request}**: {o.warning_text}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    settings = load_settings()
    chosen = [CASES[int(n) - 1] for n in argv] if argv else CASES
    outcomes = []
    for case in chosen:
        print(f"Running: {case.request} ...", flush=True)
        outcome = run_case(case, settings)
        print(f"  {'PASS' if outcome.passed else 'FAIL'} in {outcome.seconds:.0f}s: {outcome.status} {outcome.error}", flush=True)
        outcomes.append(outcome)

    report = table(outcomes)
    print("\n" + report)
    passed = sum(o.passed for o in outcomes)
    summary = (f"{passed} of {len(outcomes)} passed. LLM calls: {sum(o.llm_calls for o in outcomes)}, "
               f"Adzuna live calls: {sum(o.adzuna_calls for o in outcomes)}.")
    print(summary)
    RESULTS_FILE.write_text(f"# Run matrix results\n\nModel: `{settings.llm_model}`. {summary}\n\n{report}\n\n"
                            f"{questions_section(outcomes)}\n\n{warnings_section(outcomes)}\n", encoding="utf-8")
    print(f"Saved to {RESULTS_FILE.relative_to(ROOT)}")
    return 0 if passed == len(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
