import json
import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError

from models.request_models import ResumeAnalysisResponse


BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")


PLANNER_PROMPT = """
You are the planner agent for an agentic resume analysis workflow.
Choose the specialist agents needed to analyze this resume for the target role.
Return only valid JSON.

Available specialist agents:
- summary_agent: extracts candidate positioning and strongest evidence.
- skills_gap_agent: compares resume skills against the target role.
- ats_agent: checks ATS formatting, keyword, and clarity improvements.
- bullet_agent: rewrites resume bullets using only grounded resume evidence.
- scoring_agent: estimates role fit and final recommendation.

Required JSON structure:
{{
  "plan": ["summary_agent", "skills_gap_agent", "ats_agent", "bullet_agent", "scoring_agent"],
  "reason": "One short sentence"
}}

Target role:
{target_role}

Resume sample:
{resume_sample}
"""


SPECIALIST_PROMPT = """
You are {agent_name}, a specialist agent inside an agentic resume analyzer.
Complete your mission using only the resume context provided.
Do not invent projects, metrics, employers, education, tools, or skills.
Return only valid JSON.

Mission:
{mission}

Required JSON structure:
{{
  "findings": ["short finding"],
  "evidence": ["resume evidence used"],
  "recommendations": ["specific recommendation"]
}}

Resume context:
{context}

Target role:
{target_role}
"""


SYNTHESIS_PROMPT = """
You are the final reviewer agent for an agentic resume analysis workflow.
Combine the specialist reports into one polished response for the user.
Use only grounded evidence from the specialist reports and resume context.
Do not mention that you are an AI model.
Return only valid JSON in the required structure.
All array values must be strings only.
Do not return nested objects inside any array.

Required JSON structure:
{{
  "summary": "",
  "skills_found": [],
  "missing_skills": [],
  "ats_suggestions": [],
  "role_fit_score": "",
  "improved_bullets": ["rewritten bullet point"],
  "final_recommendation": ""
}}

Specialist reports:
{reports}

Target role:
{target_role}
"""


REPAIR_PROMPT = """
You are a JSON repair agent.
Fix the invalid response so it exactly matches the required schema.
Return only valid JSON. Keep arrays as arrays of strings.

Validation error:
{error}

Invalid response:
{raw_text}

Required JSON structure:
{{
  "summary": "",
  "skills_found": [],
  "missing_skills": [],
  "ats_suggestions": [],
  "role_fit_score": "",
  "improved_bullets": ["rewritten bullet point"],
  "final_recommendation": ""
}}
"""


SPECIALIST_MISSIONS = {
    "summary_agent": {
        "query": "candidate summary strongest experience accomplishments education",
        "mission": "Identify the candidate's strongest positioning, resume themes, and strongest evidence for the target role.",
    },
    "skills_gap_agent": {
        "query": "technical skills tools projects target role gaps missing skills",
        "mission": "List skills clearly present in the resume and important missing or weak areas for the target role.",
    },
    "ats_agent": {
        "query": "ATS keywords formatting action verbs measurable impact resume sections",
        "mission": "Find ATS, keyword, clarity, and formatting improvements that would make the resume easier to screen.",
    },
    "bullet_agent": {
        "query": "work experience projects achievements bullet points metrics impact",
        "mission": "Rewrite weak resume bullets into stronger bullets without inventing facts or metrics.",
    },
    "scoring_agent": {
        "query": "role fit recommendation strengths weaknesses target role",
        "mission": "Estimate role fit for the target role and provide a practical recommendation.",
    },
}

DEFAULT_PLAN = list(SPECIALIST_MISSIONS.keys())


class AgentPlan(BaseModel):
    plan: List[str] = Field(default_factory=lambda: DEFAULT_PLAN.copy())
    reason: str = "Run the full resume analysis workflow."


class SpecialistReport(BaseModel):
    findings: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class ResumeAnalyzer:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to backend/.env.")

        model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant") or "llama-3.1-8b-instant"
        self.llm = ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=0.2,
        )
        self.planner_prompt = ChatPromptTemplate.from_template(PLANNER_PROMPT)
        self.specialist_prompt = ChatPromptTemplate.from_template(SPECIALIST_PROMPT)
        self.synthesis_prompt = ChatPromptTemplate.from_template(SYNTHESIS_PROMPT)
        self.repair_prompt = ChatPromptTemplate.from_template(REPAIR_PROMPT)

    def analyze(self, retriever, target_role: str, cleanup=None) -> dict:
        agent_steps = []
        try:
            tools = self._build_agent_tools(retriever)
            agent_steps.append(
                "Registered LangChain tools: "
                + ", ".join(sorted(tools.keys()))
                + "."
            )

            plan = self._plan_analysis(tools["retrieve_resume_context"], target_role)
            specialist_names = self._valid_specialists(plan.plan)
            agent_steps.append(f"Planner selected: {', '.join(specialist_names)}.")
            agent_steps.append(f"Planner reason: {plan.reason}")

            reports = {}
            for agent_name in specialist_names:
                reports[agent_name] = self._run_specialist(
                    tools["retrieve_resume_context"],
                    tools["run_specialist_review"],
                    agent_name,
                    target_role,
                )
                agent_steps.append(f"{agent_name} completed its focused review.")

            result = self._synthesize(
                tools["synthesize_resume_analysis"],
                tools["validate_resume_response"],
                reports,
                target_role,
                agent_steps,
            )
            agent_steps.append("Final reviewer validated the structured response.")
            result.agent_steps = agent_steps
            return result.model_dump()
        except Exception as exc:
            raise RuntimeError(f"Agentic resume analysis failed: {exc}") from exc
        finally:
            if cleanup:
                cleanup()

    def _build_agent_tools(self, retriever):
        @tool
        def retrieve_resume_context(query: str, max_chars: int = 6000) -> str:
            """Retrieve focused resume context from the temporary vector store."""
            docs = retriever.invoke(query)
            return self._join_docs(docs, max_chars=max_chars)

        @tool
        def run_specialist_review(
            agent_name: str,
            context: str,
            target_role: str,
        ) -> str:
            """Run one specialist resume review agent and return its JSON report."""
            config = SPECIALIST_MISSIONS[agent_name]
            response = (self.specialist_prompt | self.llm).invoke(
                {
                    "agent_name": agent_name,
                    "mission": config["mission"],
                    "context": context,
                    "target_role": target_role,
                }
            )
            return response.content.strip()

        @tool
        def synthesize_resume_analysis(reports_json: str, target_role: str) -> str:
            """Synthesize specialist JSON reports into the final resume analysis JSON."""
            response = (self.synthesis_prompt | self.llm).invoke(
                {
                    "reports": reports_json,
                    "target_role": target_role,
                }
            )
            return response.content.strip()

        @tool
        def validate_resume_response(raw_text: str) -> str:
            """Validate final resume analysis JSON and repair it when needed."""
            try:
                parsed = self._parse_json(raw_text)
                payload = ResumeAnalysisResponse(**parsed).model_dump()
                return json.dumps({"status": "valid", "payload": payload})
            except (json.JSONDecodeError, ValidationError) as exc:
                repair_response = (self.repair_prompt | self.llm).invoke(
                    {
                        "error": str(exc),
                        "raw_text": raw_text,
                    }
                )
                parsed = self._parse_json(repair_response.content)
                payload = ResumeAnalysisResponse(**parsed).model_dump()
                return json.dumps({"status": "repaired", "payload": payload})

        return {
            "retrieve_resume_context": retrieve_resume_context,
            "run_specialist_review": run_specialist_review,
            "synthesize_resume_analysis": synthesize_resume_analysis,
            "validate_resume_response": validate_resume_response,
        }

    def _plan_analysis(self, retrieve_tool, target_role: str) -> AgentPlan:
        resume_sample = retrieve_tool.invoke(
            {
                "query": "overview summary skills experience projects education target role",
                "max_chars": 3500,
            }
        )
        response = (self.planner_prompt | self.llm).invoke(
            {
                "target_role": target_role,
                "resume_sample": resume_sample,
            }
        )

        try:
            parsed = self._parse_json(response.content)
            return AgentPlan(**parsed)
        except Exception:
            return AgentPlan()

    def _run_specialist(
        self,
        retrieve_tool,
        specialist_tool,
        agent_name: str,
        target_role: str,
    ) -> SpecialistReport:
        config = SPECIALIST_MISSIONS[agent_name]
        context = retrieve_tool.invoke(
            {
                "query": f"{config['query']}\nTarget role: {target_role}",
                "max_chars": 6000,
            }
        )
        raw_report = specialist_tool.invoke(
            {
                "agent_name": agent_name,
                "context": context,
                "target_role": target_role,
            }
        )

        try:
            parsed = self._parse_json(raw_report)   
            return SpecialistReport(**parsed)
        except Exception:
            return SpecialistReport(
                findings=[f"{agent_name} returned unstructured notes."],
                evidence=[raw_report.strip()[:1200]],
                recommendations=[],
            )

    def _synthesize(
        self,
        synthesize_tool,
        validate_tool,
        reports: Dict[str, SpecialistReport],
        target_role: str,
        agent_steps: List[str],
    ) -> ResumeAnalysisResponse:
        report_payload = {
            name: report.model_dump()
            for name, report in reports.items()
        }
        raw_text = synthesize_tool.invoke(
            {
                "reports_json": json.dumps(report_payload, indent=2),
                "target_role": target_role,
            }
        )
        validation_result = validate_tool.invoke({"raw_text": raw_text})
        parsed = self._parse_json(validation_result)
        if parsed["status"] == "repaired":
            agent_steps.append("Validation found a schema issue; JSON repair agent ran.")

        return ResumeAnalysisResponse(**parsed["payload"])

    @staticmethod
    def _valid_specialists(plan: List[str]) -> List[str]:
        valid = [name for name in plan if name in SPECIALIST_MISSIONS]
        return valid or DEFAULT_PLAN

    @staticmethod
    def _join_docs(docs, max_chars: int) -> str:
        text = "\n\n".join(doc.page_content for doc in docs)
        return text[:max_chars]

    @staticmethod
    def _parse_json(raw_text: str) -> dict:
        raw_text = raw_text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            raw_text = raw_text.removeprefix("json").strip()

        return json.loads(raw_text)
