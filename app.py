"""Minimal web UI (Extra C): the same agent as run.py, in the browser.

Usage:  pip install -e ".[ui]"   then   streamlit run app.py

How the pauses work here: Streamlit re-runs this script on every click, so the compiled graph
(with its MemorySaver checkpointer) and the thread_id live in st.session_state. Each click
calls graph.invoke(...) once: the first with the request, later ones with Command(resume=...)
on the SAME thread_id, exactly like the CLI loop in run.py. No agent code is UI-specific.

The LLM gateway and Adzuna client are process-wide, like in the CLI. Deployed (Streamlit Community
Cloud), several people could share the one server process, so only one run is in progress at a time.

Deployed mode is switched on by setting APP_PASSWORD (in the platform's Secrets): visitors then need
the password, and each browser session may start at most MAX_RUNS_PER_SESSION runs. Both protect the
Gemini and Adzuna quotas, which a public link would otherwise let anyone spend.
"""

import contextlib
import sys
from pathlib import Path

# Always run the code in this repository. Streamlit Community Cloud installs the package once and
# reinstalls only when requirements.txt changes, so an installed copy can lag behind new commits
# (live error: ModuleNotFoundError for a module added after the first deploy).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import hmac
import io
import os
import traceback
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from talent_scout import config
from talent_scout.concurrency import RUN_LOCK
from talent_scout.config import ConfigError, Settings, load_settings
from talent_scout.graph import build_graph
from talent_scout.llm import gateway_from_settings, set_gateway
from talent_scout.nodes.approve import APPROVED
from talent_scout.tools import adzuna_tool


# ---------- glue between the forms and the graph (pure, unit-tested) ----------


def plan_reply(plan: dict, titles: str, where: str, max_days_old: int) -> dict | str:
    """Resume value for the plan pause: only the fields the user changed, or APPROVED."""
    edits: dict = {}
    new_titles = [t.strip().lower() for t in titles.split(",") if t.strip()]
    if new_titles and new_titles != plan["titles"]:
        edits["titles"] = new_titles
    if where.strip() != plan["where"]:
        edits["where"] = where.strip()
    if max_days_old != (plan["max_days_old"] or 0):
        edits["max_days_old"] = max_days_old  # 0 means no date limit
    return edits or APPROVED  # LangGraph reads an empty dict as a map of interrupt ids, so never send {}


# ---------- deployment: secrets, password, limits ----------


def load_cloud_secrets() -> None:
    """On Community Cloud the keys live in the app's Secrets (st.secrets), not in a .env file.
    Copy them into the environment so load_settings() reads them exactly as it reads .env locally.
    Copied on every page run and overwritten, so edited Secrets apply to the next request without a
    reboot (live: with setdefault, a changed LLM_FALLBACK_MODEL kept its old value in the running app)."""
    try:
        secrets = {key: st.secrets[key] for key in st.secrets}
    except Exception:  # noqa: BLE001 - no secrets file: a local run, keys come from .env
        return
    for key, value in secrets.items():
        if isinstance(value, (str, int, float)):  # root-level values only
            os.environ[key] = str(value)


def app_password() -> str:
    return os.environ.get("APP_PASSWORD", "")


def signed_in() -> bool:
    """Password screen, shown only when APP_PASSWORD is set (deployed). A local run has none."""
    expected = app_password()
    if not expected or st.session_state.get("signed_in"):
        return True
    with st.form("password"):
        given = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if hmac.compare_digest(given.encode(), expected.encode()):  # constant-time comparison
                st.session_state.signed_in = True
                st.rerun()
            st.error("Wrong password.")
    return False


def runs_left() -> int | None:
    """Runs this browser session may still start; None means no limit (local run)."""
    if not app_password():
        return None
    return max(0, config.MAX_RUNS_PER_SESSION - st.session_state.get("runs", 0))


# ---------- running the graph ----------


def start(request: str, settings: Settings) -> None:
    s = st.session_state
    set_gateway(gateway_from_settings(settings))  # fresh LLM call counter for this run
    adzuna_tool.close_client()  # fresh Adzuna call counter for this run
    # A fresh graph per request: after a redeploy, Streamlit reloads changed modules, and a graph
    # kept from before would still run the old code (live error: an old LLMError escaped).
    s.graph = build_graph(review_plan=True)
    s.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    s.log, s.error, s.result = "", None, None
    advance({"raw_request": request})


def error_message(exc: Exception) -> str:
    """What the page says when a run stops. LLM errors carry a readable message (quota, provider down).
    Matched by class name, not isinstance: after a redeploy Streamlit reloads modules, and a run
    started before it raises the old LLMError class."""
    if any(cls.__name__ == "LLMError" for cls in type(exc).__mro__):
        return str(exc)
    traceback.print_exc()  # full details go to the server log (Streamlit Cloud: Manage app)
    return f"Unexpected error ({type(exc).__name__}). Click 'New request' to try again."


class LiveLog(io.StringIO):
    """Collects the agent's status lines and shows them on the page as they are printed,
    so a 1 to 3 minute run never looks frozen."""

    def __init__(self, placeholder: Any) -> None:
        super().__init__()
        self.placeholder = placeholder

    def write(self, text: str) -> int:
        written = super().write(text)
        if "\n" in text:  # one refresh per finished line
            self.placeholder.code(self.getvalue(), language=None)
        return written


def advance(value: object) -> None:
    """One graph step: run until the next pause or the end; keep the node status lines as a log."""
    s = st.session_state
    lock = RUN_LOCK  # one run at a time per server process (concurrency.py)
    if not lock.acquire(blocking=False):
        s.error = "Another run is in progress on this server. Click 'New request' and try again in a minute."
        return
    if isinstance(value, dict) and "raw_request" in value:
        s.runs = s.get("runs", 0) + 1  # counted only once the run really starts
    try:
        with st.status("The agent is working (usually 1 to 3 minutes)...", expanded=True):
            log = LiveLog(st.empty())
            try:
                with contextlib.redirect_stdout(log):
                    s.result = s.graph.invoke(value, s.config)
            except Exception as exc:  # noqa: BLE001 - the page shows a message, never a stack trace
                s.error = error_message(exc)
    finally:
        lock.release()
    s.log += log.getvalue()
    if s.error or "__interrupt__" not in (s.result or {}):
        adzuna_tool.close_client()


def reset() -> None:
    for key in ("result", "error", "log", "config"):
        st.session_state.pop(key, None)


# ---------- screens ----------


def request_screen(settings: Settings) -> None:
    st.write("Enter a role and a location, and optionally seniority (or years of experience) and work mode. The agent asks if anything is unclear, shows you its search plan, "
             "then builds a market brief from real Adzuna postings.")
    left = runs_left()
    if left == 0:
        st.info(f"This demo allows {config.MAX_RUNS_PER_SESSION} runs per visit, to protect the API quotas.")
        return
    if left is not None:
        st.caption(f"Runs left in this visit: {left}")
    with st.form("request"):
        text = st.text_input("Hiring request", placeholder="Data Analyst, Bangalore, 1 year experience")
        if st.form_submit_button("Start") and text.strip():
            start(text.strip(), settings)
            st.rerun()


def questions_screen(payload: dict) -> None:
    st.subheader(f"A few questions (round {payload['round']} of {config.MAX_CLARIFY_ROUNDS})")
    with st.form(f"questions-{payload['round']}"):
        answers = [st.text_input(q, key=f"answer-{payload['round']}-{i}") for i, q in enumerate(payload["questions"])]
        st.caption("Leave an answer empty to let the agent choose a sensible default.")
        if st.form_submit_button("Send answers"):
            advance(Command(resume=answers))
            st.rerun()


def plan_screen(plan: dict) -> None:
    st.subheader("Search plan")
    st.write(f"Country: **{config.COUNTRY_NAMES.get(plan['country'], plan['country'])}**. "
             "Approve the plan as it is, or change any field before the search starts.")
    with st.form("plan"):
        titles = st.text_input("Job titles to search (comma-separated)", ", ".join(plan["titles"]))
        where = st.text_input("Location (empty = the whole country)", plan["where"])
        days = st.number_input("Only postings from the last N days (0 = no limit)", min_value=0, step=1,
                               value=plan["max_days_old"] or 0)
        if st.form_submit_button("Run the search"):
            advance(Command(resume=plan_reply(plan, titles, where, int(days))))
            st.rerun()


# Colour of the outlook box: green, amber, red. Same three labels as the Brief model.
OUTLOOK_BOX = {"Favourable": st.success, "Competitive": st.warning, "Hard to fill": st.error}


def outlook_box(brief: Any) -> None:
    """Show the hiring outlook at the top, so it is not lost inside the brief text."""
    outlook = brief.hiring_outlook
    if outlook is None:  # insufficient data: the brief deliberately has no outlook (D8)
        st.info("No hiring outlook: too few relevant postings to judge this market.")
    else:
        basis = "".join(f"  \n- {item}" for item in outlook.basis)  # the signals code used to decide the label
        OUTLOOK_BOX[outlook.label](f"**Hiring outlook: {outlook.label}**  \n{outlook.reason}  \n_Decided by code from:_{basis}")


def brief_screen(result: dict) -> None:
    brief = result["final_brief"]
    outlook_box(brief)
    st.markdown(result["markdown"])
    left, right = st.columns(2)
    left.download_button("Download brief.json", brief.model_dump_json(indent=2), file_name="brief.json")
    right.download_button("Download brief.md", result["markdown"], file_name="brief.md")


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", page_icon=":mag:")
    st.title("Talent Market Scout")
    load_cloud_secrets()
    if not signed_in():
        st.stop()
    try:
        settings = load_settings()
    except ConfigError as exc:  # same fail-fast check as the CLI
        st.error(f"Configuration error: {exc}")
        st.stop()

    s = st.session_state
    if "graph" not in s:
        s.graph = build_graph(review_plan=True)  # one checkpointer per browser session

    result, error = s.get("result"), s.get("error")
    if error:
        st.error(f"Stopped: {error}")
    elif result is None:
        request_screen(settings)
    elif "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if "plan" in payload:
            plan_screen(payload["plan"])
        else:
            questions_screen(payload)
    else:
        brief_screen(result)

    if result is not None or error:
        if st.button("New request"):
            reset()
            st.rerun()
        with st.expander("Agent log"):
            st.code(s.get("log") or "(nothing yet)", language=None)


if __name__ == "__main__":  # `streamlit run app.py` runs the script as __main__; tests import plan_reply
    main()
