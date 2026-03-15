"""
models.py — Pydantic output schemas for structured agent responses.

CREWAI CONCEPT: output_pydantic
When a task has `output_pydantic=SomeModel`, CrewAI forces the agent
to return JSON that matches the schema, giving you typed, validated output
instead of free-form text.
"""

from pydantic import BaseModel, Field


class CountryImpactReport(BaseModel):
    """Structured report for a single country's AI impact analysis."""
    country:                str        = Field(..., description="Country name")
    key_ai_products:        list[str]  = Field(..., description="Top AI products affecting this country")
    it_sector_impact:       str        = Field(..., description="How AI is reshaping the IT sector")
    job_market_effect:      str        = Field(..., description="Effect on jobs")
    top_companies_adapting: list[str]  = Field(..., description="Companies leading AI adoption")
    risk_level:             str        = Field(..., description="Low / Medium / High disruption risk")
