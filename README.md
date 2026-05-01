# Resume Analyzer MVP

A small resume analyzer built with FastAPI, React, LangChain, Google Gemini, local Sentence Transformers embeddings, and ChromaDB.

The app lets a user upload a resume PDF, optionally enter a target role, and returns:

- Resume summary
- Key skills found
- Missing or improvement areas
- ATS-friendly suggestions
- Role-fit score
- Suggested improved bullet points
- Final recommendation

## Project Structure

```text
backend/
  main.py
  requirements.txt
  .env.example
  services/
    pdf_loader.py
    vector_store.py
    resume_analyzer.py
  models/
    request_models.py
frontend/
  package.json
  public/
    index.html
  src/
    App.js
    App.css
    api.js
    index.js
    components/
      ResumeUpload.js
      AnalysisResult.js
```

## Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` and add your Google AI Studio key:

```bash
GEMINI_API_KEY=your_google_ai_studio_api_key_here
```

Run the API:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

## Frontend Setup

Open a second terminal:

```bash
cd frontend
npm install
npm start
```

React will run at:

```text
http://localhost:3000
```

## How It Works

1. React sends the PDF and optional target role to `POST /analyze-resume`.
2. FastAPI saves the upload temporarily.
3. `pypdf` extracts resume text.
4. LangChain splits the text into chunks.
5. `sentence-transformers/all-MiniLM-L6-v2` creates local embeddings.
6. ChromaDB stores vectors in a temporary local collection for the request.
7. Relevant chunks are retrieved for resume analysis.
8. LangChain sends the context to Gemini `gemini-2.5-flash`.
9. The backend validates and returns structured JSON.
10. React displays the result in clean sections.

The first backend analysis may take longer because the local embedding model needs to download once.

## API

### `GET /health`

Returns:

```json
{
  "status": "ok"
}
```

### `POST /analyze-resume`

Form fields:

- `resume`: PDF file
- `target_role`: optional string

Returns:

```json
{
  "summary": "",
  "skills_found": [],
  "missing_skills": [],
  "ats_suggestions": [],
  "role_fit_score": "",
  "improved_bullets": [],
  "final_recommendation": ""
}
```

## Notes

- API keys are read from `GEMINI_API_KEY`; no keys are hardcoded.
- CORS is enabled for `http://localhost:3000`.
- ChromaDB storage is temporary per upload and cleaned after analysis.
- The app handles missing API key, invalid PDFs, empty extracted text, and Gemini failures.
