from typing import List

from pydantic import BaseModel, Field


class ResumeAnalysisResponse(BaseModel):
    summary: str
    skills_found: List[str]
    missing_skills: List[str]
    ats_suggestions: List[str]
    role_fit_score: str
    improved_bullets: List[str]
    final_recommendation: str
    agent_steps: List[str] = Field(default_factory=list)
