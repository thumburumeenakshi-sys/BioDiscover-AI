
import React, { useEffect, useState } from "react";
import axios from "axios";

import {
  Brain,
  Upload,
  RefreshCw,
  Activity,
  UserCheck,
  Database,
  GitBranch,
  ShieldCheck,
  AlertTriangle,
  CheckCircle,
  Cpu,
  Clock
} from "lucide-react";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend
} from "recharts";

import "./GhostPopulation.css";
import "./CustomModels.css";

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "/api/adaptive");

const pct = (v) =>
  v == null ? "N/A" : `${(v * 100).toFixed(1)}%`;

const pretty = (v) =>
  String(v ?? "N/A").replaceAll("_", " ");

export default function AdaptiveEngine() {

  const [summary, setSummary] = useState(null);
  const [queue, setQueue] = useState([]);
  const [labels, setLabels] = useState([]);
  const [models, setModels] = useState([]);
  const [history, setHistory] = useState([]);
  const [drifts, setDrifts] = useState([]);

  const [file, setFile] = useState(null);
  const [selected, setSelected] = useState(null);
  const [reviewer, setReviewer] = useState("");
  const [label, setLabel] = useState("");
  const [notes, setNotes] = useState("");

  const [modality, setModality] = useState("image");
  const [observation, setObservation] = useState(null);
  const [training, setTraining] = useState(null);
  const [drift, setDrift] = useState(null);

  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  async function loadData() {

    const responses = await Promise.all([
      axios.get(`${API}/summary`),
      axios.get(`${API}/queue`),
      axios.get(`${API}/labels`),
      axios.get(`${API}/model-registry`),
      axios.get(`${API}/training-history`),
      axios.get(`${API}/drift-history`)
    ]);

    setSummary(responses[0].data);
    setQueue(responses[1].data.observations);

    setLabels([
      ...responses[2].data.known_species,
      ...responses[2].data.special_labels
    ]);

    setModels(responses[3].data.models);
    setHistory(responses[4].data.runs);
    setDrifts(responses[5].data.reports);
  }

  async function run(action, task) {

    setBusy(action);
    setError("");
    setMessage("");

    try {
      await task();
    } catch (err) {
      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : err.message || "Operation failed"
      );
    } finally {
      setBusy("");
    }
  }

  useEffect(() => {
    run("loading", loadData);
  }, []);

  async function uploadObservation() {

    if (!file) return;

    await run("upload", async () => {

      setObservation(null);

      if (file.size > 50 * 1024 * 1024) {
        throw new Error("Maximum file size is 50 MB.");
      }

      const form = new FormData();
      form.append("file", file);

      const response = await axios.post(
        `${API}/observe`, form
      );

      setObservation(response.data);

      setMessage(
        response.data.duplicate
          ? "Observation already registered."
          : "Observation added to review queue."
      );

      setFile(null);

      await loadData();
    });
  }

  async function review(decision) {

    if (!selected) return;

    await run("review", async () => {

      if (!reviewer.trim()) {
        throw new Error("Enter reviewer name.");
      }

      if (decision === "verified" && !label) {
        throw new Error("Select a verified label.");
      }

      await axios.post(`${API}/feedback`, {
        observation_id: selected.observation_id,
        decision,
        reviewer,
        verified_label:
          decision === "verified" ? label : null,
        notes
      });

      setSelected(null);
      setLabel("");
      setNotes("");

      setMessage("Human feedback saved successfully.");

      await loadData();
    });
  }

  async function analyzeDrift() {

    await run("drift", async () => {

      setDrift(null);

      const response = await axios.post(
        `${API}/drift/${modality}`
      );

      setDrift(response.data);

      await loadData();
    });
  }

  async function retrain() {

    await run("training", async () => {

      setTraining(null);

      const response = await axios.post(
        `${API}/retrain/${modality}`
      );

      setTraining(response.data);

      await loadData();
    });
  }

  const metrics = [
    ["Total observations", summary?.total_observations],
    ["Pending reviews", summary?.pending_reviews],
    ["Verified observations", summary?.verified_observations],
    ["Human corrections", summary?.human_corrections],
    ["Training eligible", summary?.training_eligible_samples],
    ["Rejected observations", summary?.rejected_observations],
    ["Registered models", summary ? models.length : null],
    ["Training runs", summary ? history.length : null]
  ];

  const eligible = modality === "image"
    ? summary?.image_training_samples
    : summary?.audio_training_samples;

  const comparison = training?.candidate_metrics
    ? [
        ["Accuracy", "accuracy"],
        ["Precision", "precision"],
        ["Recall", "recall"],
        ["F1-score", "f1_score"],
        ["Species accuracy", "species_accuracy"]
      ].map(([name, key]) => ({
        name,
        baseline: training.baseline_metrics[key] * 100,
        candidate: training.candidate_metrics[key] * 100
      }))
    : [];

  const mediaURL = selected
    ? `${API}/observation/${selected.observation_id}/media`
    : "";

  return (
    <div className="gp-page cm-page">

      <section className="gp-hero cm-hero">

        <div>

          <div className="cm-eyebrow">
            <Brain size={18} />
            CONTINUOUS LEARNING SYSTEM
          </div>

          <h1>Adaptive AI Engine</h1>

          <p>
            Human-guided learning, intelligent review
            prioritization, distribution monitoring
            and safe model evolution.
          </p>

          <div className="cm-tags">
            <span>Active Learning</span>
            <span>Human-in-the-loop</span>
            <span>Drift Detection</span>
            <span>Versioned Retraining</span>
          </div>

        </div>

        <div className="cm-hero-icon">
          <Brain size={85} strokeWidth={1} />
        </div>

      </section>

      <div className="cm-toolbar">

        <span className="cm-label">
          ADAPTIVE INTELLIGENCE OVERVIEW
        </span>

        <button
          className="gp-button"
          disabled={!!busy}
          onClick={() => run("refresh", loadData)}
        >
          <RefreshCw size={17} />
          Refresh
        </button>

      </div>

      {busy && (
        <div className="cm-success">
          <RefreshCw
            className="gp-spin"
            size={20}
          />
          Processing {busy}...
        </div>
      )}

      {error && (
        <div className="cm-warning">
          <AlertTriangle size={20} />
          {error}
        </div>
      )}

      {message && (
        <div className="cm-success">
          <CheckCircle size={20} />
          {message}
        </div>
      )}

      <div className="cm-metric-grid">

        {metrics.map(([name, value]) => (
          <div className="cm-metric" key={name}>
            <span>{name}</span>
            <strong>{value ?? "—"}</strong>
          </div>
        ))}

      </div>

      {/* OBSERVATION UPLOAD */}

      <section className="gp-panel">

        <h2>
          <Upload size={22} />
          Register New Observation
        </h2>

        <p className="cm-muted">
          Upload a new wildlife observation.
          Existing dataset files are excluded
          to prevent exact-duplicate data leakage.
        </p>

        <label className="cm-upload">

          <Upload size={32} />

          <strong>
            {file ? file.name : "Select image or audio"}
          </strong>

          <span>
            JPG, PNG, WEBP, WAV, MP3, FLAC, OGG
          </span>

          <input
            type="file"
            accept=".jpg,.jpeg,.png,.webp,.wav,.mp3,.flac,.ogg"
            disabled={!!busy}
            onChange={(e) => {
              setFile(e.target.files?.[0] || null);
              e.target.value = "";
            }}
          />

        </label>

        <button
          className="cm-predict-button"
          disabled={!file || !!busy}
          onClick={uploadObservation}
        >
          <Brain size={18} />
          Analyze & Register Observation
        </button>

        {observation?.prediction && (

          <div className="cm-details">

            <div>
              <span>AI prediction</span>
              <strong>
                {observation.prediction.prediction}
              </strong>
            </div>

            <div>
              <span>Confidence</span>
              <strong>
                {pct(observation.prediction.confidence)}
              </strong>
            </div>

            <div>
              <span>Review priority</span>
              <strong>
                {pct(observation.priority_score)}
              </strong>
            </div>

            <div>
              <span>Review status</span>
              <strong>Pending human review</strong>
            </div>

          </div>

        )}

      </section>

      {/* ACTIVE LEARNING QUEUE */}

      <section className="gp-panel">

        <h2>
          <UserCheck size={22} />
          Active Learning Review Queue
        </h2>

        <p className="cm-muted">
          Uncertain observations receive higher
          review priority.
        </p>

        <div className="gp-table-wrap">

          <table className="gp-table">

            <thead>
              <tr>
                <th>Observation</th>
                <th>Modality</th>
                <th>Candidate</th>
                <th>Confidence</th>
                <th>Priority</th>
                <th>Action</th>
              </tr>
            </thead>

            <tbody>

              {queue.map((item) => (
                <tr key={item.observation_id}>

                  <td>{item.filename}</td>
                  <td>{item.modality}</td>
                  <td>{item.candidate_species}</td>
                  <td>{pct(item.confidence)}</td>
                  <td>{pct(item.priority_score)}</td>

                  <td>
                    <button
                      className="gp-button"
                      disabled={!!busy}
                      onClick={() => {
                        setSelected(item);
                        setLabel("");
                        setNotes("");
                      }}
                    >
                      Review
                    </button>
                  </td>

                </tr>
              ))}

              {!queue.length && (
                <tr>
                  <td colSpan={6}>
                    No pending observations.
                  </td>
                </tr>
              )}

            </tbody>

          </table>

        </div>

        {selected && (

          <div className="cm-prediction-grid"
            style={{ marginTop: 20 }}>

            <div className="cm-result">

              <h3>Observation evidence</h3>

              <div className="cm-preview">

                {selected.modality === "image" ? (
                  <img
                    src={mediaURL}
                    alt="Observation for verification"
                  />
                ) : (
                  <audio controls src={mediaURL} />
                )}

              </div>

              <p>{selected.filename}</p>

              <p className="cm-muted">
                AI candidate: {selected.candidate_species}
              </p>

              <p className="cm-muted">
                Status: {pretty(selected.prediction_status)}
              </p>

            </div>

            <div className="cm-result">

              <h3>Human Verification</h3>

              <div style={{
                display: "grid",
                gap: 12
              }}>

                <label>Reviewer name</label>

                <input
                  style={fieldStyle}
                  value={reviewer}
                  disabled={!!busy}
                  placeholder="Enter reviewer name"
                  onChange={e => setReviewer(e.target.value)}
                />

                <label>Verified species label</label>

                <select
                  style={fieldStyle}
                  value={label}
                  disabled={!!busy}
                  onChange={e => setLabel(e.target.value)}
                >

                  <option value="">
                    Select verified label
                  </option>

                  {labels
                    .filter(item =>
                      selected.modality !== "image" ||
                      item !== "environmental_noise"
                    )
                    .map(item => (
                      <option key={item} value={item}>
                        {pretty(item)}
                      </option>
                    ))
                  }

                </select>

                <label>Verification notes</label>

                <textarea
                  style={fieldStyle}
                  value={notes}
                  rows={3}
                  disabled={!!busy}
                  placeholder="Evidence supporting the label"
                  onChange={e => setNotes(e.target.value)}
                />

                <button
                  className="cm-predict-button"
                  disabled={
                    !!busy ||
                    !reviewer.trim() ||
                    !label
                  }
                  onClick={() => review("verified")}
                >
                  <CheckCircle size={18} />
                  Verify & Save Feedback
                </button>

                <button
                  className="gp-button"
                  disabled={!!busy || !reviewer.trim()}
                  onClick={() => review("rejected")}
                >
                  Reject Observation
                </button>

                <button
                  className="gp-button"
                  disabled={!!busy}
                  onClick={() => setSelected(null)}
                >
                  Cancel Review
                </button>

              </div>

            </div>

          </div>

        )}

      </section>

      {/* ADAPTIVE OPERATIONS */}

      <div className="cm-toolbar">

        <h2>Adaptive Model Operations</h2>

        <div className="cm-tabs">

          {["image", "audio"].map(item => (

            <button
              key={item}
              disabled={!!busy}
              className={`gp-button ${
                modality === item ? "cm-active" : ""
              }`}
              onClick={() => {
                setModality(item);
                setDrift(null);
                setTraining(null);
              }}
            >
              {item === "image" ? "Image" : "Audio"}
            </button>

          ))}

        </div>

      </div>

      <div className="cm-version-grid">

        <section className="gp-panel">

          <h2>
            <Activity size={22} />
            Data Drift Detection
          </h2>

          <p className="cm-muted">
            Compare recent observations against
            original training feature distributions.
          </p>

          <button
            className="cm-predict-button"
            disabled={!!busy}
            onClick={analyzeDrift}
          >
            <Activity size={18} />
            Analyze Data Drift
          </button>

          {drift && (

            <>

              <div className="cm-big-number">
                {drift.drift_score ?? "N/A"}
              </div>

              <div className="cm-status">
                {pretty(drift.drift_status)}
              </div>

              <p>
                Samples: {drift.sample_count}
                {" / "}
                {drift.minimum_samples} minimum
              </p>

              <p className="cm-muted">
                {drift.recommendation}
              </p>

            </>

          )}

        </section>

        <section className="gp-panel">

          <h2>
            <Cpu size={22} />
            Adaptive Retraining
          </h2>

          <p className="cm-muted">
            Retrain using original training data
            and verified new observations.
          </p>

          <div className="cm-big-number">
            {eligible ?? "—"} / 5
          </div>

          <p className="cm-muted">
            Minimum verified samples
          </p>

          <div className="cm-progress">

            <div style={{
              width: `${Math.min(
                100, ((eligible ?? 0) / 5) * 100
              )}%`
            }} />

          </div>

          <button
            className="cm-predict-button"
            disabled={!!busy || (eligible ?? 0) < 5}
            onClick={retrain}
          >
            <RefreshCw size={18} />
            Start Adaptive Retraining
          </button>

          {training && (

            <div className={
              training.validation_passed
                ? "cm-success"
                : "cm-warning"
            }>
              {training.recommendation ||
                training.message}
            </div>

          )}

        </section>

      </div>

      {/* TRAINING RESULTS */}

      {training?.candidate_metrics && (

        <section className="gp-panel">

          <h2>Adaptive Model Performance</h2>

          <div className="cm-details">

            <div>
              <span>Candidate version</span>
              <strong>{training.candidate_version}</strong>
            </div>

            <div>
              <span>F1-score change</span>
              <strong>
                {(training.f1_improvement * 100).toFixed(2)}
                {" percentage points"}
              </strong>
            </div>

            <div>
              <span>Feedback samples used</span>
              <strong>{training.feedback_samples}</strong>
            </div>

            <div>
              <span>Deployment status</span>
              <strong>{training.deployment_status}</strong>
            </div>

          </div>

          <div className="cm-chart">

            <ResponsiveContainer width="100%" height="100%">

              <BarChart data={comparison}>

                <CartesianGrid
                  stroke="#243244"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="name"
                  stroke="#94a3b8"
                  tick={{ fontSize: 10 }}
                />

                <YAxis
                  domain={[0, 100]}
                  unit="%"
                  stroke="#94a3b8"
                />

                <Tooltip contentStyle={{
                  background: "#0f172a",
                  border: "1px solid #334155"
                }} />

                <Legend />

                <Bar
                  dataKey="baseline"
                  name="Base V2"
                  fill="#64748b"
                />

                <Bar
                  dataKey="candidate"
                  name="Adaptive Candidate"
                  fill="#2dd4bf"
                />

              </BarChart>

            </ResponsiveContainer>

          </div>

        </section>

      )}

      {/* MODEL REGISTRY */}

      <section className="gp-panel">

        <h2>
          <GitBranch size={22} />
          Model Version Registry
        </h2>

        <div className="gp-table-wrap">

          <table className="gp-table">

            <thead>
              <tr>
                <th>Version</th>
                <th>Modality</th>
                <th>Algorithm</th>
                <th>Status</th>
              </tr>
            </thead>

            <tbody>

              {models.map(model => (
                <tr key={model.registry_id}>
                  <td>{model.model_version}</td>
                  <td>{model.modality}</td>
                  <td>{model.algorithm}</td>
                  <td>
                    <span className="cm-status">
                      {model.deployment_status}
                    </span>
                  </td>
                </tr>
              ))}

            </tbody>

          </table>

        </div>

      </section>

      {/* TRAINING HISTORY */}

      <section className="gp-panel">

        <h2>
          <Clock size={22} />
          Adaptive Training History
        </h2>

        <div className="gp-table-wrap">

          <table className="gp-table">

            <thead>
              <tr>
                <th>Version</th>
                <th>Modality</th>
                <th>Feedback</th>
                <th>Training samples</th>
                <th>Status</th>
              </tr>
            </thead>

            <tbody>

              {history.map(run => (
                <tr key={run.run_id}>
                  <td>{run.candidate_version}</td>
                  <td>{run.modality}</td>
                  <td>{run.feedback_samples}</td>
                  <td>{run.training_samples}</td>
                  <td>{run.status}</td>
                </tr>
              ))}

              {!history.length && (
                <tr>
                  <td colSpan={5}>
                    No adaptive training runs yet.
                  </td>
                </tr>
              )}

            </tbody>

          </table>

        </div>

      </section>

      {/* DRIFT HISTORY */}

      <section className="gp-panel">

        <h2>
          <Database size={22} />
          Drift Monitoring History
        </h2>

        <div className="gp-table-wrap">

          <table className="gp-table">

            <thead>
              <tr>
                <th>Modality</th>
                <th>Samples</th>
                <th>Drift score</th>
                <th>Status</th>
              </tr>
            </thead>

            <tbody>

              {drifts.map(report => (
                <tr key={report.report_id}>
                  <td>{report.modality}</td>
                  <td>{report.sample_count}</td>
                  <td>{report.drift_score ?? "N/A"}</td>
                  <td>{pretty(report.drift_status)}</td>
                </tr>
              ))}

              {!drifts.length && (
                <tr>
                  <td colSpan={4}>
                    No drift reports yet.
                  </td>
                </tr>
              )}

            </tbody>

          </table>

        </div>

      </section>

      <div className="cm-warning">

        <ShieldCheck size={24} />

        <div>

          <strong>Safe Adaptive Learning</strong>

          <p>
            Verified feedback only. Existing models
            remain unchanged. Automatic deployment
            is disabled. Independent testing and
            confidence recalibration are required.
          </p>

        </div>

      </div>

    </div>
  );
}

const fieldStyle = {
  width: "100%",
  boxSizing: "border-box",
  padding: "12px",
  background: "#0f172a",
  border: "1px solid #334155",
  borderRadius: "10px",
  color: "#e2e8f0",
  fontSize: "14px"
};
