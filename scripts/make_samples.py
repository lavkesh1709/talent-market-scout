"""Generate samples/ (deliverable 2): one clear and one ambiguous request, run live end to end.

Usage:  python scripts/make_samples.py            (both samples)
        python scripts/make_samples.py 2          (only sample 2, e.g. after an LLM quota stop)

Each sample folder gets brief.json, brief.md and questions.json (every pause: the questions or
the search plan shown, and the scripted answer given). Live calls: real LLM, Adzuna through the cache.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `run` (run.py) imports when started from scripts/

from run import run  # noqa: E402
from talent_scout.config import load_settings  # noqa: E402
from talent_scout.llm import LLMError, gateway_from_settings, set_gateway  # noqa: E402
from talent_scout.nodes.approve import APPROVED  # noqa: E402
from talent_scout.tools import adzuna_tool  # noqa: E402

SAMPLES = [
    # (folder, request, scripted answers to clarifying questions, one per round)
    ("clear_data_analyst_bangalore", "Data Analyst, Bangalore", []),
    ("ambiguous_engineer_texas", "Engineer, Texas", ["Software engineer, in Austin"]),
]


def make_sample(folder: str, request: str, answers: list[str]) -> None:
    pauses: list[dict] = []
    remaining = list(answers)

    def answer(questions: list[str], round_no: int) -> str:
        reply = remaining.pop(0) if remaining else ""
        pauses.append({"pause": "clarifying questions", "round": round_no, "questions": questions, "answer": reply})
        print(f"  asked (round {round_no}): {questions} -> {reply!r}")
        return reply

    def review(plan: dict) -> str:
        pauses.append({"pause": "search plan review", "plan": plan, "answer": APPROVED})
        print(f"  plan shown: {plan['titles']} in '{plan['where'] or 'whole country'}' -> approved")
        return APPROVED

    set_gateway(gateway_from_settings(load_settings()))
    adzuna_tool.close_client()  # fresh call counter for this sample
    result = run(request, answer, review)
    adzuna_tool.close_client()

    out = ROOT / "samples" / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(result["final_brief"].model_dump_json(indent=2), encoding="utf-8")
    (out / "brief.md").write_text(result["markdown"], encoding="utf-8")
    (out / "questions.json").write_text(json.dumps({"request": request, "pauses": pauses}, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"  saved {out.relative_to(ROOT)} (status {result['final_brief'].status})")


def main(argv: list[str]) -> int:
    chosen = [SAMPLES[int(n) - 1] for n in argv] if argv else SAMPLES
    for folder, request, answers in chosen:
        print(f"Sample: {request}")
        try:
            make_sample(folder, request, answers)
        except LLMError as exc:  # e.g. quota: stop cleanly; the existing sample files are left untouched
            print(f"  stopped: {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
