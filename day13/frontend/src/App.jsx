import { useState } from "react";
import { predictChurn } from "./services/api";
import "./App.css";

const initialForm = {
  age: 35,
  tenure: 4,
  monthly_charges: 2500,
  support_calls: 3,
  contract: "Monthly",
};

function App() {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleChange(event) {
  const { name, value } = event.target;

  setForm((previous) => ({
    ...previous,
    [name]: name === "contract"
      ? value
      : Number(value),
  }));
}

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const prediction = await predictChurn(form);
      setResult(prediction);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="container">
      <header className="header">
        <div>
          <p className="eyebrow">MACHINE LEARNING APPLICATION</p>
          <h1>Customer Churn Predictor</h1>
          <p className="subtitle">
            Predict customer churn risk using a trained ML pipeline.
          </p>
        </div>
        <span className="status">API-powered</span>
      </header>

      <section className="dashboard">
        <form className="panel" onSubmit={handleSubmit}>
          <h2>Customer information</h2>

         <label>
  Age (years)
  <input
    type="number"
    name="age"
    min="18"
    max="80"
    value={form.age}
    onChange={handleChange}
    required
  />
</label>

<label>
  Tenure (months)
  <input
    type="number"
    name="tenure"
    min="0"
    max="120"
    value={form.tenure}
    onChange={handleChange}
    required
  />
</label>

<label>
  Monthly charges (₹)
  <input
    type="number"
    name="monthly_charges"
    min="500"
    max="10000"
    value={form.monthly_charges}
    onChange={handleChange}
    required
  />
</label>

<label>
  Support calls
  <input
    type="number"
    name="support_calls"
    min="0"
    max="15"
    value={form.support_calls}
    onChange={handleChange}
    required
  />
</label>

<label>
  Contract
  <select
    name="contract"
    value={form.contract}
    onChange={handleChange}
  >
    <option value="Monthly">Monthly</option>
    <option value="Quarterly">Quarterly</option>
    <option value="Annual">Annual</option>
  </select>
</label>

          <button disabled={loading}>
            {loading ? "Analyzing..." : "Predict Churn"}
          </button>
        </form>

        <section className="panel result-panel">
          <h2>Prediction results</h2>

          {!result && !error && (
            <div className="empty">
              <div className="empty-icon">◎</div>
              <h3>Awaiting customer data</h3>
              <p>Submit the form to generate a churn prediction.</p>
            </div>
          )}

          {error && <p className="error">{error}</p>}

          {result && (
            <div className="result">
              <p className="eyebrow">CHURN PROBABILITY</p>
              <div className="score">
                {(result.churn_probability * 100).toFixed(1)}%
              </div>

              <div className="progress">
                <div
                  className="progress-fill"
                  style={{
                    width: `${result.churn_probability * 100}%`,
                  }}
                />
              </div>

              <p className={`risk ${result.risk_level.toLowerCase()}`}>
                {result.risk_level} risk
              </p>

              <h3>{result.message}</h3>

              <p className="recommendation">
                {result.churn_prediction === 1
                  ? "Consider reviewing this customer's experience and offering appropriate retention support."
                  : "Continue normal customer engagement and monitor future changes."}
              </p>
            </div>
          )}
        </section>
      </section>

      <footer>
        Model inference powered by FastAPI + Scikit-learn
      </footer>
    </main>
  );
}

export default App;