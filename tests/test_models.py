"""Models import, validate the saved fixtures, and keep the rules from DESIGN.md 4.2."""

import inspect

import pytest
from pydantic import BaseModel, ValidationError

from conftest import load_fixture
from talent_scout import models
from talent_scout.models import (
    Brief,
    BriefDraft,
    HiringOutlook,
    Insight,
    IntakeResult,
    Job,
    MarketStats,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryStats,
)
from talent_scout.tools.adzuna_client import map_results

ALL_MODELS = [cls for _, cls in inspect.getmembers(models, inspect.isclass) if issubclass(cls, BaseModel) and cls is not BaseModel]


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
def test_every_field_has_a_description(model: type[BaseModel]) -> None:
    # Descriptions double as prompt guidance for structured output (DESIGN.md 4.2).
    missing = [name for name, f in model.model_fields.items() if not f.description]
    assert missing == []


@pytest.mark.parametrize(
    "fixture", ["in_data_analyst_bangalore_p1", "in_data_analyst_bangalore_p2", "us_software_engineer_austin_rpp100"]
)
def test_fixture_postings_validate_and_round_trip(fixture: str) -> None:
    jobs, skipped = map_results(load_fixture(fixture)["body"])
    assert len(jobs) == 50 and skipped == 0
    for job in jobs:
        assert Job.model_validate_json(job.model_dump_json()) == job


def test_intake_result_accepts_typical_llm_output_with_nulls() -> None:
    result = IntakeResult.model_validate(
        {
            "request": {"role": "Engineer", "role_family_clear": False, "location_text": "Texas",
                        "location_scope": "region", "country_code": "us", "seniority": None,
                        "work_mode": None, "currency": None},
            "is_clear": False,
            "questions": ["Do you mean software, civil or mechanical engineering?"],
            "assumptions": [],
        }
    )
    assert result.request.location_scope == "region" and len(result.questions) == 1


def test_llm_models_produce_json_schemas() -> None:
    for model in (IntakeResult, models.SearchPlan, models.PostingSkills, BriefDraft):
        schema = model.model_json_schema()
        assert schema["properties"]


def test_literals_reject_invented_values() -> None:
    with pytest.raises(ValidationError):
        HiringOutlook(label="Easy", reason="x")
    with pytest.raises(ValidationError):
        models.InsightDraft(statement="x", metric_ref="vibes")


def salary_stats(n: int = 6) -> SalaryStats:
    return SalaryStats(currency="INR", median=1_500_000, p25=1_100_000, p75=1_800_000, n_disclosed=n,
                       disclosure_share=n / 100)


def market_stats() -> MarketStats:
    return MarketStats(
        n_found=100, n_unique=99, n_relevant=80,
        top_employers=[("AstraZeneca", 4), ("Smiths Detection", 3)],
        employer_concentration_top5=0.15, median_age_days=12.0, share_posted_last_14d=0.55,
        top_titles=[("Data Analyst", 40)], salary=salary_stats(),
    )


def ok_brief() -> Brief:
    return Brief(
        status="ok", role="Data Analyst", location="Bangalore",
        summary="Demand is steady. Pay is rarely disclosed.",
        insights=[Insight(statement="80 relevant postings.", metric_ref="volume", confidence="High",
                          n_postings=80, evidence_ids=["1", "2"])],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(low=1_100_000, high=1_800_000, currency="INR",
                                   basis="25th to 75th percentile of 6 disclosed salaries"),
            top_skills=["SQL", "Power BI"],
        ),
        hiring_outlook=HiringOutlook(label="Competitive", reason="Many employers are hiring, based on posting data only."),
        stats=market_stats(),
        run_notes=RunNotes(postings_found=100, postings_relevant=80),
    )


def test_full_brief_round_trips_through_json() -> None:
    brief = ok_brief()
    assert Brief.model_validate_json(brief.model_dump_json()) == brief


def test_ok_brief_requires_an_outlook() -> None:
    data = ok_brief().model_dump()
    data["hiring_outlook"] = None
    with pytest.raises(ValidationError, match="needs a hiring outlook"):
        Brief.model_validate(data)


def test_insufficient_data_brief_has_no_outlook_or_recommendations() -> None:
    empty = Brief(status="insufficient_data", role="Underwater Welder", location="Pune",
                  summary="No relevant postings were found.", run_notes=RunNotes())
    assert empty.hiring_outlook is None and empty.recommendations is None
    with pytest.raises(ValidationError, match="no outlook"):
        Brief(status="insufficient_data", role="x", location="y", summary="z", run_notes=RunNotes(),
              hiring_outlook=HiringOutlook(label="Favourable", reason="r"))


def test_evidence_ids_capped_at_three() -> None:
    with pytest.raises(ValidationError):
        Insight(statement="s", metric_ref="volume", confidence="Low", n_postings=4, evidence_ids=["1", "2", "3", "4"])
