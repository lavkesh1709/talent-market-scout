"""`ask_user` node: the human-in-the-loop pause (DESIGN.md 5.2 and 9).

Why this node is so small: when the run resumes, LangGraph re-runs the node from the top,
and `interrupt()` then returns the user's answer instead of pausing. Anything placed
before `interrupt()` would run twice, so nothing with side effects goes there.
The loop "ask again" is the graph edge ask_user -> intake -> route_after_intake,
never a `while` loop around interrupt().
"""

from langgraph.types import interrupt

from talent_scout.models import QA
from talent_scout.state import State


def ask_user(state: State) -> dict:
    questions = state.get("pending_questions", [])
    rounds = state.get("clarify_rounds", 0)

    answer = interrupt({"questions": questions, "round": rounds + 1})  # pauses here; returns the resume value

    return {"clarifications": pair_answers(questions, answer), "clarify_rounds": rounds + 1}


def pair_answers(questions: list[str], answer: object) -> list[QA]:
    """Match the resume value to the questions. Vague or empty answers are kept as-is (edge case 4)."""
    if isinstance(answer, list):
        answers = [str(a) if a is not None else "" for a in answer]
        answers += [""] * (len(questions) - len(answers))  # missing answers become empty
        return [QA(question=q, answer=a.strip()) for q, a in zip(questions, answers)]
    # One string for several questions: keep it as one answer to all of them; intake re-reads it anyway.
    text = "" if answer is None else str(answer).strip()
    return [QA(question=" / ".join(questions) or "(no question)", answer=text)]
