import { useState } from "react";

function ResumeUpload({ onAnalyze, loading }) {
  const [file, setFile] = useState(null);
  const [targetRole, setTargetRole] = useState("");
  const [localError, setLocalError] = useState("");

  const handleSubmit = (event) => {
    event.preventDefault();
    setLocalError("");

    if (!file) {
      setLocalError("Please choose a resume PDF.");
      return;
    }

    if (file.type !== "application/pdf") {
      setLocalError("Only PDF files are supported.");
      return;
    }

    if (typeof onAnalyze !== "function") {
      setLocalError("Resume analyzer is not ready. Please refresh the page.");
      return;
    }

    onAnalyze({ file, targetRole });
  };

  return (
    <form className="upload-panel" onSubmit={handleSubmit}>
      <label>
        Resume PDF
        <input
          type="file"
          accept="application/pdf"
          onChange={(event) => setFile(event.target.files[0])}
        />
      </label>

      <label>
        Target role
        <input
          type="text"
          placeholder="Automation Engineer, DevOps Engineer, AI Engineer"
          value={targetRole}
          onChange={(event) => setTargetRole(event.target.value)}
        />
      </label>

      {localError && <p className="form-error">{localError}</p>}

      <button type="submit" disabled={loading}>
        {loading ? "Analyzing..." : "Analyze Resume"}
      </button>
    </form>
  );
}

export default ResumeUpload;
