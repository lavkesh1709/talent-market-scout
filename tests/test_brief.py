"""M8: synthesize_brief, validate_brief (number check and rules), the retry loop, finalize and render."""

import json
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from conftest import load_fixture
from fakes import FakeGateway, brief_data, fixture_client, good_draft, intake_result, tool_call
from talent_scout import config, llm, stats
from talent_scout.graph import build_graph
from talent_scout.models import BriefDraft, HiringRequest, InsightDraft, PostingSkills, SearchPlan
from talent_scout.nodes.brief import assemble_brief, brief_input, synthesize_brief
from talent_scout.nodes.finalize import finalize
from talent_scout.nodes.validate import (
    allowed_numbers,
    brief_errors,
    names_other_label,
    states_value,
    sentence_count,
    unknown_numbers,
    validate_brief,
)
from talent_scout.render import render_markdown
from talent_scout.routing import route_after_validate
from talent_scout.tools import adzuna_tool
from talent_scout.tools.adzuna_client import map_results

NOW = datetime(2026, 12, 14, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def reset_gateway() -> Iterator[None]:
    yield
    llm.set_gateway(None)  # type: ignore[arg-type]


def use(fake: FakeGateway) -> FakeGateway:
    llm.set_gateway(fake)  # type: ignore[arg-type]
    return fake


def bangalore_state(n_disclosed_override: int | None = None) -> dict:
    """A state as it stands after analyze_batches, built from the real Bangalore fixture."""
    jobs, _ = map_results(load_fixture("in_data_analyst_bangalore_p1")["body"])
    counts = {"found": 50, "unique": len(jobs), "relevant": len(jobs), "analysed": len(jobs), "skills_analysed": len(jobs)}
    findings = [PostingSkills(job_id=j.id, skills=["SQL", "Excel"] if n % 2 else ["SQL"]) for n, j in enumerate(jobs)]
    s = stats.market_stats(jobs, counts, "INR", NOW)
    if n_disclosed_override is not None:
        s.salary.n_disclosed = n_disclosed_override
    return {
        "request": HiringRequest(role="Data Analyst", location_text="Bangalore", country_code="in"),
        "search_plan": SearchPlan(title_variants=["data analyst"], where="Bangalore", country_code="in"),
        "jobs_relevant": jobs, "counts": counts, "stats": s, "skill_findings": findings,
        "assumptions": [], "broaden_log": [], "errors": [], "clarifications": [],
    }


def draft_for(state: dict, **changes) -> BriefDraft:
    good = good_draft(json.loads(json.dumps(brief_input(state))))
    return good.model_copy(update=changes)


# ---------- the number check ----------


def test_sentence_count_keeps_decimals_inside_one_sentence() -> None:
    assert sentence_count("Pay is 1.45 million INR a year.") == 1
    assert sentence_count("Demand is high. Pay is low! Why?") == 3


def test_numbers_from_the_data_pass_in_any_common_format() -> None:
    allowed = allowed_numbers({"median": 1450000, "relevant": 49, "share_pct": 68})
    text = "Median pay is ₹14.5 lakh (1,450,000 INR, about 1.45 million); 68% of 49 postings name SQL in 2026."
    assert unknown_numbers(text, allowed) == []


def test_an_invented_number_is_flagged() -> None:
    allowed = allowed_numbers({"relevant": 49, "share_pct": 68})
    assert [tok for tok, _ in unknown_numbers("73% of 120 postings ask for SQL.", allowed)] == ["73%", "120"]


def test_small_counts_are_not_policed() -> None:
    # Words like "top 5" or "3 skills" are phrasing, not statistics (numbers under 10 are ignored).
    assert unknown_numbers("The top 5 employers and 3 skills stand out.", set()) == []


# ---------- validator rules ----------


def test_a_good_draft_passes_every_check() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    brief = assemble_brief(draft_for(state), state)
    assert brief_errors(brief, allowed_numbers(brief_input(state))) == []


def test_each_rule_reports_a_clear_error() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    allowed = allowed_numbers(brief_input(state))
    bad = draft_for(
        state,
        summary="One long sentence only.",
        insights=[InsightDraft(statement="Demand is 73% higher than last year.", metric_ref="volume")],
        recommended_job_title="Chief Data Wizard",
        outlook_reason="Many postings. Few employers.",
    )
    errors = " | ".join(brief_errors(assemble_brief(bad, state), allowed))
    for expected in ("exactly one sentence", "2 to 3 sentences", "3 to 8 insights", "metric_ref 'salary'",
                     "metric_ref 'skills'", "'73%'", "copied exactly from top_titles"):
        assert expected in errors


def test_thin_salary_data_must_be_called_out() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    assert state["stats"].salary.n_disclosed < config.SALARY_MEDIUM_MIN  # the fixture has few real salaries
    draft = draft_for(state)
    draft.insights[1] = InsightDraft(statement="Salaries look healthy.", metric_ref="salary")
    errors = brief_errors(assemble_brief(draft, state), allowed_numbers(brief_input(state)))
    assert any("rarely disclosed" in e for e in errors)


def test_a_widened_search_must_be_mentioned_in_the_summary() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    brief = assemble_brief(draft_for(state, summary="Demand is steady. Pay is rarely stated."), state)
    errors = brief_errors(brief, allowed_numbers(brief_input(state)), widened_to="India")
    assert errors == ["The search was widened to all of India: say so in the summary."]


# ---------- assembly by code ----------


def test_code_assigns_confidence_evidence_salary_band_and_skills() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    brief = assemble_brief(draft_for(state), state)
    s = state["stats"]
    by_ref = {i.metric_ref: i for i in brief.insights}
    assert by_ref["volume"].n_postings == s.n_relevant
    assert by_ref["salary"].confidence == "Low" and by_ref["salary"].n_postings == s.salary.n_disclosed
    assert all(len(i.evidence_ids) <= 3 for i in brief.insights)
    assert brief.skill_counts[0].skill == "SQL" and brief.skill_counts[0].count == s.n_relevant
    assert brief.recommendations.top_skills[:2] == ["SQL", "Excel"]
    assert brief.recommendations.salary_band.low == s.salary.p25
    assert f"of {s.salary.n_disclosed} disclosed salaries" in brief.recommendations.salary_band.basis


def test_the_llm_sees_only_computed_numbers_not_postings() -> None:
    fake = use(FakeGateway([]))
    state = bangalore_state()
    synthesize_brief(state)
    prompt = fake.brief_prompts[0][-1].content
    data = brief_data(fake.brief_prompts[0])
    assert data["postings"]["relevant"] == state["stats"].n_relevant
    assert state["jobs_relevant"][0].description[:40] not in prompt  # no raw posting text


# ---------- retry loop ----------


def test_errors_are_fed_back_into_the_retry_prompt() -> None:
    fake = use(FakeGateway([]))
    synthesize_brief({**bangalore_state(), "validation_errors": ["Write 3 to 8 insights (there are 1)."], "attempts": 1})
    assert "Write 3 to 8 insights (there are 1)." in fake.brief_prompts[0][-1].content


def test_route_retries_until_three_attempts() -> None:
    assert route_after_validate({"validation_errors": ["x"], "attempts": 1}) == "synthesize_brief"
    assert route_after_validate({"validation_errors": ["x"], "attempts": 3}) == "finalize"
    assert route_after_validate({"validation_errors": [], "attempts": 1}) == "finalize"


def graph_fake(drafts: list[BriefDraft] | None = None) -> FakeGateway:
    """Intake is clear and the model searches both fixture pages, so the run reaches the brief."""
    searches = [tool_call("data analyst", call_id="c1"), tool_call("data analyst", page=2, call_id="c2")]
    return FakeGateway([intake_result()], tool_replies=searches, drafts=drafts)


def run_full_graph(fake: FakeGateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, thread: str) -> dict:
    client, _ = fixture_client(tmp_path)
    monkeypatch.setattr(adzuna_tool, "_client", client)
    use(fake)
    return build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": thread}})


def bad_draft() -> BriefDraft:
    return BriefDraft(summary="Too short.", insights=[InsightDraft(statement="Demand rose 73%.", metric_ref="volume")],
                      recommended_job_title="Chief Data Wizard",
                      outlook_reason="Based on posting data only.")


def test_a_bad_draft_is_caught_and_the_retry_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     outputs_in_tmp: Path) -> None:
    fake = graph_fake(drafts=[bad_draft()])  # then the default good draft
    result = run_full_graph(fake, tmp_path, monkeypatch, "retry-ok")
    assert result["attempts"] == 2 and result["validation_errors"] == []
    assert len(fake.brief_prompts) == 2 and "rejected" in fake.brief_prompts[1][-1].content
    assert result["final_brief"].run_notes.warnings == []


def test_after_three_bad_drafts_the_best_brief_ships_with_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    outputs_in_tmp: Path) -> None:
    fake = graph_fake(drafts=[bad_draft()] * 4)
    result = run_full_graph(fake, tmp_path, monkeypatch, "retry-max")
    assert result["attempts"] == config.MAX_BRIEF_ATTEMPTS and len(fake.brief_prompts) == 3
    warnings = result["final_brief"].run_notes.warnings
    assert any(w.startswith("Unresolved check after 3 attempts") for w in warnings)
    assert (outputs_in_tmp / "retry-max" / "brief.json").exists()


# ---------- finalize and render ----------


def test_finalize_writes_json_and_markdown_that_agree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      outputs_in_tmp: Path) -> None:
    result = run_full_graph(graph_fake(), tmp_path, monkeypatch, "full")
    brief = result["final_brief"]
    assert brief.status == "ok"
    saved = json.loads((outputs_in_tmp / "full" / "brief.json").read_text(encoding="utf-8"))
    assert saved["summary"] == brief.summary and saved["skill_counts"] == []  # fake extractor finds no skills
    assert (outputs_in_tmp / "full" / "brief.md").read_text(encoding="utf-8") == result["markdown"]


def test_markdown_shows_outlook_insights_band_skills_and_run_notes() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    brief = assemble_brief(draft_for(state), state)
    md = render_markdown(brief)
    n = state["stats"].n_relevant
    assert md.startswith("# Market brief: Data Analyst in Bangalore")
    assert "**Hiring outlook: Competitive.**" in md and "no data on candidate supply" in md
    assert f"(Low confidence, {state['stats'].salary.n_disclosed} postings)" in md
    assert "**Job title to advertise:**" in md and "INR a year" in md
    assert f"| SQL | {n} | 100% |" in md
    assert "## Run notes" in md and "LLM calls used:" in md


def test_finalize_node_adds_unresolved_errors_to_warnings(outputs_in_tmp: Path) -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    state.update(brief=assemble_brief(draft_for(state), state), validation_errors=["something left"], attempts=3)
    out = finalize(state, {"configurable": {"thread_id": "fin"}})  # type: ignore[arg-type]
    assert out["final_brief"].run_notes.warnings == ["Unresolved check after 3 attempts: something left"]
    assert "- Warning: Unresolved check after 3 attempts: something left" in out["markdown"]


def test_validate_node_uses_the_widened_flag_from_broaden_log() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    state["broaden_log"] = ["Level 2 (...): widened location from Bangalore to all of India"]
    state["brief"] = assemble_brief(draft_for(state, summary="Demand is steady. Pay is rarely stated."), state)
    assert validate_brief(state)["validation_errors"] == ["The search was widened to all of India: say so in the summary."]


# ---------- edge case 17: data source fully down ----------


def test_adzuna_down_ends_with_an_insufficient_data_brief_naming_the_cause(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outputs_in_tmp: Path) -> None:
    import httpx
    from tenacity import wait_none

    from talent_scout.tools.adzuna_client import AdzunaClient

    sent: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(401, json={"exception": "AUTH_FAIL"})

    client = AdzunaClient("id", "key", cache_dir=tmp_path / "cache", max_calls=12,
                          http=httpx.Client(transport=httpx.MockTransport(refuse)), wait=wait_none())
    monkeypatch.setattr(adzuna_tool, "_client", client)
    use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")]))
    result = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "down"}})

    brief = result["final_brief"]
    assert brief.status == "insufficient_data" and brief.hiring_outlook is None
    assert "data source was unavailable" in brief.summary
    assert result.get("broaden_count", 0) == 0  # no point broadening against a dead API
    assert len(sent) == 1  # 401 is not retried
    assert (outputs_in_tmp / "down" / "brief.md").exists()


def test_window_lengths_are_data_so_they_may_be_quoted() -> None:
    use(FakeGateway([]))
    allowed = allowed_numbers(brief_input(bangalore_state()))
    assert unknown_numbers("Most postings appeared in the last 14 days; few are older than 30 days.", allowed) == []


def test_no_skills_insight_is_required_when_no_skills_were_found() -> None:
    use(FakeGateway([]))
    state = {**bangalore_state(), "skill_findings": []}
    draft = draft_for(state)
    draft.insights[2] = InsightDraft(statement="Most postings appeared recently.", metric_ref="recency")
    assert brief_errors(assemble_brief(draft, state), allowed_numbers(brief_input(state))) == []


def test_salaries_reach_the_model_as_whole_numbers() -> None:
    use(FakeGateway([]))
    salary = brief_input(bangalore_state())["salary"]
    assert all(isinstance(salary[k], int) for k in ("median", "p25", "p75"))


def test_non_annual_salaries_show_in_market_data_and_may_be_quoted() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    state["stats"].salary.n_not_annual = 2
    assert brief_input(state)["salary"]["not_annual_excluded"] == 2  # the model may quote it
    md = render_markdown(assemble_brief(draft_for(state), state))
    assert "2 non-annual figures left out" in md


# ---------- quality fixes: separators, evidence links, outlook definitions, work mode ----------


@pytest.mark.parametrize("raw, shown", [
    ("A median of 169050 USD a year.", "A median of 169,050 USD a year."),
    ("Between 70000 and 133490 GBP.", "Between 70,000 and 133,490 GBP."),
    ("Already 1,450,000 INR or 14,50,000 INR.", "Already 1,450,000 INR or 14,50,000 INR."),  # left alone
    ("In 2026, 1.45 million, 4 of 49 postings.", "In 2026, 1.45 million, 4 of 49 postings."),  # years, decimals
])
def test_plain_large_numbers_get_thousands_separators(raw: str, shown: str) -> None:
    from talent_scout.nodes.brief import with_separators

    assert with_separators(raw) == shown


def test_separators_still_pass_the_number_check() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    median = brief_input(state)["salary"]["median"]
    draft = draft_for(state)
    draft.insights[1] = InsightDraft(statement=f"Pay is rarely disclosed; the median is {median} INR a year.",
                                     metric_ref="salary")
    brief = assemble_brief(draft, state)
    assert f"{median:,}" in brief.insights[1].statement
    assert brief_errors(brief, allowed_numbers(brief_input(state))) == []


def test_each_insight_links_to_the_real_postings_behind_it() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    brief = assemble_brief(draft_for(state), state)
    cited = {i for insight in brief.insights for i in insight.evidence_ids}
    assert {p.id for p in brief.evidence} == cited and len(brief.evidence) == len(cited)  # each once
    first = brief.evidence[0]
    assert first.url and first.url.startswith("https://www.adzuna.in/details/") and "?" not in first.url
    md = render_markdown(brief)
    assert f"({first.url})" in md and "  - Examples: [" in md


def test_the_outlook_labels_are_defined_for_the_model() -> None:
    from talent_scout.prompts import BRIEF_SYSTEM

    # The client's definitions, so the reason explains the label in the client's terms. The label itself
    # is decided by code: when the model chose, it once called strong demand "Favourable".
    assert "Favourable: plenty of talent relative to demand" in BRIEF_SYSTEM
    assert "ALREADY DECIDED by code" in BRIEF_SYSTEM and "MIDDLE 50%" in BRIEF_SYSTEM


def test_the_outlook_label_comes_from_code_not_from_the_model() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    data = brief_input(state)
    label = data["outlook"]["label"]
    brief = assemble_brief(draft_for(state, outlook_reason="Many employers are hiring, based on posting data only."), state)
    assert brief.hiring_outlook.label == label and brief.hiring_outlook.basis == data["outlook"]["decided_by"]
    assert "Decided by code from: " in render_markdown(brief)


def test_an_outlook_reason_that_argues_for_another_label_or_invents_numbers_is_rejected() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    allowed = allowed_numbers(brief_input(state))
    label = brief_input(state)["outlook"]["label"]
    other = "Hard to fill" if label != "Hard to fill" else "Favourable"
    reason = f"The market looks {other.lower()} because 87% of roles stay open, based on posting data only."
    errors = " | ".join(brief_errors(assemble_brief(draft_for(state, outlook_reason=reason), state), allowed))
    assert "must not suggest another label" in errors and "outlook reason uses '87%'" in errors


def test_names_other_label() -> None:
    assert names_other_label("Hard to fill: roles stay open.", "Competitive")
    assert not names_other_label("Plenty of talent, and standard pay is competitive.", "Favourable")
    assert not names_other_label("Many employers compete, based on posting data only.", "Competitive")


def test_middle_50_percent_wording_passes_the_number_check() -> None:
    # Live run: the prompt asked for "the middle 50%" but 50 was not in the data, so 3 drafts were rejected.
    use(FakeGateway([]))
    allowed = allowed_numbers(brief_input(bangalore_state()))
    text = "The middle 50% of disclosed salaries fall between 151,500 USD and 192,875 USD a year."
    assert [tok for tok, _ in unknown_numbers(text, allowed) if tok == "50%"] == []


def test_a_budget_appears_in_the_data_the_checker_and_the_markdown() -> None:
    from talent_scout.budget import budget_check

    use(FakeGateway([]))
    state = bangalore_state()
    salaries = stats.disclosed_salaries(state["jobs_relevant"], "INR")
    state["stats"].budget = budget_check("12 LPA", "INR", salaries)
    data = brief_input(state)
    assert data["budget"]["as_written"] == "12 LPA" and data["budget"]["yearly"] == 1_200_000
    assert 1_200_000 in allowed_numbers(data)  # the model may quote the budget
    md = render_markdown(assemble_brief(draft_for(state), state))
    assert "- **Budget check:** Your budget of 1,200,000 INR a year ('12 LPA')" in md


# ---------- specific findings (assignment: "briefs are specific") ----------


def test_a_salary_insight_without_the_median_is_rejected() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    allowed = allowed_numbers(brief_input(state))
    vague = draft_for(state, insights=[
        InsightDraft(statement="There are 49 relevant postings.", metric_ref="volume"),
        InsightDraft(statement="Pay is rarely disclosed in these postings.", metric_ref="salary"),
        InsightDraft(statement="SQL appears in 49 postings.", metric_ref="skills")])
    errors = " | ".join(brief_errors(assemble_brief(vague, state), allowed))
    assert "The salary insight must state the median" in errors


def test_few_salaries_need_no_separate_pay_transparency_insight() -> None:
    use(FakeGateway([]))
    state = bangalore_state()
    good = draft_for(state)
    repeated = good.model_copy(update={"insights": [*good.insights, InsightDraft(
        statement="Only a few postings state pay.", metric_ref="pay_transparency")]})
    errors = " | ".join(brief_errors(assemble_brief(repeated, state), allowed_numbers(brief_input(state))))
    assert "drop the pay_transparency insight" in errors


def test_states_value_reads_units() -> None:
    assert states_value("median 1,100,000 INR", 1_100_000) and states_value("about 11 lakh a year", 1_100_000)
    assert states_value("1.1 million", 1_100_000) and not states_value("1,450,000 INR", 1_100_000)


def test_percent_words_become_percent_signs() -> None:
    from talent_scout.nodes.brief import with_separators

    assert with_separators("46 percent of postings, 11 per cent disclose pay") == "46% of postings, 11% disclose pay"
