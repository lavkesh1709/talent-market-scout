"""Pydantic models (DESIGN.md section 4.2).

M1 adds only `Job`, because the Adzuna client returns it. The other models follow in M2.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class Job(BaseModel):
    """One job posting, normalised from an Adzuna search result."""

    id: str = Field(description="Adzuna posting id")
    title: str = Field(description="Job title as posted")
    company: str | None = Field(default=None, description="Employer name, if given")
    location: str | None = Field(default=None, description="Location display name, if given")
    description: str = Field(default="", description="Posting text; Adzuna returns a truncated snippet")
    created: datetime | None = Field(default=None, description="When the posting was created (UTC), if parseable")
    salary_min: float | None = Field(default=None, description="Lower salary bound as given by Adzuna")
    salary_max: float | None = Field(default=None, description="Upper salary bound as given by Adzuna")
    salary_is_predicted: bool | None = Field(
        default=None, description="True if Adzuna estimated the salary instead of the employer stating it"
    )
    contract_type: str | None = Field(default=None, description="e.g. 'permanent' or 'contract', if given")
    url: str | None = Field(default=None, description="Link to the posting on Adzuna")
