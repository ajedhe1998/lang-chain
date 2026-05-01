import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from models.request_models import ResumeAnalysisResponse


BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

ANALYSIS_QUERY = """
Find the strongest evidence in this resume for summary, skills, gaps, ATS fixes,
role fit, and improved bullet points.
"""


PROMPT_TEMPLATE = """
You are an expert resume reviewer and ATS optimization assistant.
Analyze the resume context below for the target role.
Give practical, honest, and specific suggestions.
Do not invent experience that is not present in the resume.
Return only valid JSON in the required structure.
All array values must be strings only.
Do not return nested objects inside any array.
For improved_bullets, return an array of rewritten bullet point strings only.


Required JSON structure:
{{
  "summary": "",
  "skills_found": [],
  "missing_skills": [],
  "ats_suggestions": [],
  "role_fit_score": "",
  "improved_bullets": [
  "Rewrite this as a stronger bullet point",
  "Rewrite another bullet point with measurable impact"],
  "final_recommendation": ""
}}

Resume context:
{context}

Target role:
{target_role}
"""


class ResumeAnalyzer:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to backend/.env.")

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.2,
        )
        self.prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    def analyze(self, retriever, target_role: str, cleanup=None) -> dict:
        try:
            docs = retriever.invoke(f"{ANALYSIS_QUERY}\nTarget role: {target_role}")
            context = "\n\n".join(doc.page_content for doc in docs)

            chain = self.prompt | self.llm
            response = chain.invoke(
                {
                    "context": context,
                    "target_role": target_role,
                }
            )

            raw_text = response.content.strip()
            parsed = self._parse_json(raw_text)
            return ResumeAnalysisResponse(**parsed).model_dump()
        except Exception as exc:
            raise RuntimeError(f"Gemini API failure or invalid model response: {exc}") from exc
        finally:
            if cleanup:
                cleanup()

    @staticmethod
    def _parse_json(raw_text: str) -> dict:
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            raw_text = raw_text.removeprefix("json").strip()

        return json.loads(raw_text)
