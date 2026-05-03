import os
import tempfile
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from services.pdf_loader import extract_text_from_pdf
from services.resume_analyzer import ResumeAnalyzer
from services.vector_store import build_resume_retriever


BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

app = FastAPI(title="Resume Analyzer API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze-resume")
async def analyze_resume(
    resume: UploadFile = File(...),
    target_role: Optional[str] = Form(default="General role"),
):
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is missing. Add it to backend/.env before starting the API.",
        )

    if not resume.filename or not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF resume.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(await resume.read())
            temp_path = temp_file.name

        resume_text = extract_text_from_pdf(temp_path)
        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text was found in the PDF. Try a text-based resume PDF.",
            )

        retriever, cleanup_vector_store = build_resume_retriever(resume_text)
        analyzer = ResumeAnalyzer()
        return analyzer.analyze(
            retriever,
            target_role or "General role",
            cleanup=cleanup_vector_store,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Resume analysis failed: {exc}",
        ) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
