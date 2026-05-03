function ListSection({ title, items }) {
  return (
    <section className="result-section">
      <h2>{title}</h2>
      {items?.length ? (
        <ul>
          {items.map((item, index) => (
            <li key={`${title}-${index}`}>{item}</li>
          ))}
        </ul>
      ) : (
        <p>No items returned.</p>
      )}
    </section>
  );
}

function AnalysisResult({ result }) {
  return (
    <div className="results">
      <section className="result-section">
        <h2>Resume Summary</h2>
        <p>{result.summary}</p>
      </section>

      <ListSection title="Key Skills Found" items={result.skills_found} />
      <ListSection title="Missing / Improvement Areas" items={result.missing_skills} />
      <ListSection title="ATS-Friendly Suggestions" items={result.ats_suggestions} />

      <section className="result-section score-section">
        <h2>Role-Fit Score</h2>
        <p>{result.role_fit_score}</p>
      </section>

      <ListSection title="Suggested Improved Bullet Points" items={result.improved_bullets} />

      <section className="result-section">
        <h2>Final Recommendation</h2>
        <p>{result.final_recommendation}</p>
      </section>

      <ListSection title="Agent Workflow" items={result.agent_steps} />
    </div>
  );
}

export default AnalysisResult;
