import { useState } from "react";

import { analyzeResume } from "./api";
import AnalysisResult from "./components/AnalysisResult";
import ResumeUpload from "./components/ResumeUpload";
import "./App.css";

function App() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleAnalyze = async ({ file, targetRole }) => {
    setError("");
    setResult(null);
    setLoading(true);

    try {
      const data = await analyzeResume(file, targetRole);
      setResult(data);
    } catch (err) {
      const message =
        err.response?.data?.detail ||
        "Something went wrong while analyzing the resume.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="app-shell">
      <section className="intro">
        <p className="eyebrow">Agentic LangChain + Groq Resume Analyzer</p>
        <h1>Run a multi-agent resume review for role fit and ATS improvements</h1>
      </section>

      <ResumeUpload onAnalyze={handleAnalyze} loading={loading} />

      {error && <div className="error-message">{error}</div>}
      {result && <AnalysisResult result={result} />}
    </main>
  );
}

export default App;
