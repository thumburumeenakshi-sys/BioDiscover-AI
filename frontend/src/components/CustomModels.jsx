
import React, { useEffect, useState } from "react";
import axios from "axios";

import {
  Brain,
  Image,
  AudioLines,
  Cpu,
  Upload,
  RefreshCw,
  AlertTriangle,
  GitBranch,
  SlidersHorizontal,
  CheckCircle,
  FlaskConical,
  ShieldCheck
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

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "/api/custom-models");

const percent = (value) =>
  value == null
    ? "N/A"
    : `${(value * 100).toFixed(1)}%`;

export default function CustomModels() {
  const [data, setData] = useState(null);
  const [modality, setModality] = useState("image");
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);

  async function loadModels() {
    setLoading(true);
    setError("");

    try {
      const response = await axios.get(
        `${API}/summary`
      );

      setData(response.data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Unable to load custom models."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadModels();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }

    const url = URL.createObjectURL(file);

    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  function changeModality(value) {
    setModality(value);
    setFile(null);
    setResult(null);
    setError("");
  }

  function selectFile(event) {
    const selected = event.target.files?.[0];

    if (!selected) return;

    setError("");
    setResult(null);
    setFile(null);

    const extension = selected.name
      .split(".")
      .pop()
      .toLowerCase();

    const allowed =
      modality === "image"
        ? ["jpg", "jpeg", "png", "webp"]
        : ["wav", "mp3", "flac", "ogg"];

    if (!allowed.includes(extension)) {
      setError("Unsupported file format.");
      return;
    }

    if (selected.size > 50 * 1024 * 1024) {
      setError("Maximum file size is 50 MB.");
      return;
    }

    setFile(selected);
  }

  async function predict() {
    if (!file || predicting) return;

    setPredicting(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();

      formData.append("file", file);

      const response = await axios.post(
        `${API}/predict`,
        formData
      );

      setResult(response.data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Prediction failed."
      );
    } finally {
      setPredicting(false);
    }
  }

  const selected = data?.modalities?.[modality];

  const baseline = selected?.baseline;
  const candidate = selected?.candidate;
  const thresholds = selected?.thresholds;

  const optimized = thresholds?.optimized_thresholds;
  const original = thresholds?.baseline_thresholds;

  const comparison = candidate?.algorithm_comparison?.map(
    (item) => ({
      algorithm: item.algorithm,
      accuracy: Number(
        (item.accuracy * 100).toFixed(1)
      ),
      f1: Number(
        (item.f1_score * 100).toFixed(1)
      ),
      species: Number(
        (item.species_accuracy * 100).toFixed(1)
      )
    })
  ) || [];

  const versionComparison = baseline && candidate
    ? [
        {
          metric: "Accuracy",
          baseline: baseline.accuracy * 100,
          candidate: candidate.accuracy * 100
        },
        {
          metric: "Precision",
          baseline: baseline.precision * 100,
          candidate: candidate.precision * 100
        },
        {
          metric: "Recall",
          baseline: baseline.recall * 100,
          candidate: candidate.recall * 100
        },
        {
          metric: "F1-score",
          baseline: baseline.f1_score * 100,
          candidate: candidate.f1_score * 100
        }
      ]
    : [];

  const thresholdComparison = original && optimized
    ? [
        {
          metric: "Species recognition",
          before: original.known_species_recognition_rate * 100,
          after: optimized.known_species_recognition_rate * 100
        },
        {
          metric: "Unknown review",
          before: original.simulated_unknown_review_rate * 100,
          after: optimized.simulated_unknown_review_rate * 100
        },
        {
          metric: "Unknown false acceptance",
          before: original.simulated_unknown_false_acceptance_rate * 100,
          after: optimized.simulated_unknown_false_acceptance_rate * 100
        }
      ]
    : [];

  const tooltipStyle = {
    background: "#0f172a",
    border: "1px solid #334155",
    borderRadius: "12px",
    color: "#e2e8f0"
  };

  return (
    <div className="gp-page cm-page">

      <section className="gp-hero cm-hero">
        <div>
          <div className="cm-eyebrow">
            <Brain size={18} />
            MODEL DEVELOPMENT LAB
          </div>

          <h1>Custom AI Models</h1>

          <p>
            Advanced feature extraction, intelligent
            classifier selection and confidence-aware
            biodiversity recognition.
          </p>

          <div className="cm-tags">
            <span>Transfer Learning</span>
            <span>Hyperparameter Search</span>
            <span>Open-set Recognition</span>
          </div>
        </div>

        <div className="cm-hero-icon">
          <Brain size={90} strokeWidth={1} />
        </div>
      </section>

      <div className="cm-toolbar">
        <div className="cm-tabs">

          <button
            className={`gp-button ${
              modality === "image" ? "cm-active" : ""
            }`}
            disabled={predicting}
            onClick={() => changeModality("image")}
          >
            <Image size={18} />
            Image Model
          </button>

          <button
            className={`gp-button ${
              modality === "audio" ? "cm-active" : ""
            }`}
            disabled={predicting}
            onClick={() => changeModality("audio")}
          >
            <AudioLines size={18} />
            Audio Model
          </button>

        </div>

        <button
          className="gp-button"
          onClick={loadModels}
          disabled={loading}
        >
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="cm-warning">
          <AlertTriangle size={20} />
          <span>{error}</span>
        </div>
      )}

      {loading && (
        <div className="gp-loading">
          Loading model intelligence...
        </div>
      )}

      {!loading && selected && (
        <>

          <div className="cm-version-grid">

            <div className="gp-panel cm-version">
              <GitBranch size={24} />

              <span className="cm-label">
                DEFAULT MODEL
              </span>

              <h2>Version 1.0</h2>

              <div className="cm-big-number">
                {percent(baseline.accuracy)}
              </div>

              <p>Validation accuracy</p>

              <span className="cm-version-tag">
                Active baseline
              </span>
            </div>

            <div className="gp-panel cm-version cm-candidate">
              <FlaskConical size={24} />

              <span className="cm-label">
                EXPERIMENTAL MODEL
              </span>

              <h2>Version 2.0</h2>

              <div className="cm-big-number">
                {percent(candidate.accuracy)}
              </div>

              <p>Validation accuracy</p>

              <span className="cm-version-tag">
                Candidate · Review required
              </span>
            </div>

          </div>

          <div className="cm-metric-grid">

            {[
              ["Precision", percent(candidate.precision)],
              ["Recall", percent(candidate.recall)],
              ["F1-score", percent(candidate.f1_score)],
              ["Species accuracy", percent(candidate.species_accuracy)],
              ["Training samples", candidate.training_samples],
              ["Validation samples", candidate.validation_samples],
              ["Feature dimensions", candidate.feature_count],
              ["Configurations tested", candidate.candidate_count]
            ].map(([label, value]) => (
              <div className="gp-panel cm-metric" key={label}>
                <span>{label}</span>
                <strong>{value}</strong>
              </div>
            ))}

          </div>

          <section className="gp-panel">
            <h2>
              <Cpu size={21} />
              Selected Model Architecture
            </h2>

            <div className="cm-details">

              <div>
                <span>Best algorithm</span>
                <strong>{candidate.algorithm}</strong>
              </div>

              <div>
                <span>Feature extractor</span>
                <strong>{candidate.feature_extractor}</strong>
              </div>

              <div>
                <span>Evaluation split</span>
                <strong>{candidate.evaluation_split}</strong>
              </div>

              <div>
                <span>Test data used for training</span>
                <strong>
                  {candidate.test_data_used ? "Yes" : "No"}
                </strong>
              </div>

            </div>

            <h3>Selected hyperparameters</h3>

            <div className="cm-parameters">
              {Object.entries(
                candidate.best_parameters || {}
              ).map(([key, value]) => (
                <div key={key}>
                  <span>{key}</span>
                  <strong>{String(value)}</strong>
                </div>
              ))}
            </div>

          </section>

          <section className="gp-panel">
            <h2>Model Version Comparison</h2>

            <div className="cm-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={versionComparison}>
                  <CartesianGrid
                    stroke="#243244"
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    dataKey="metric"
                    stroke="#94a3b8"
                  />

                  <YAxis
                    domain={[0, 100]}
                    stroke="#94a3b8"
                    unit="%"
                  />

                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />

                  <Bar
                    dataKey="baseline"
                    name="Version 1.0"
                    fill="#64748b"
                    radius={[5, 5, 0, 0]}
                  />

                  <Bar
                    dataKey="candidate"
                    name="Version 2.0"
                    fill="#2dd4bf"
                    radius={[5, 5, 0, 0]}
                  />

                </BarChart>
              </ResponsiveContainer>
            </div>

          </section>

          <section className="gp-panel">
            <h2>Algorithm Performance Comparison</h2>

            <div className="cm-chart cm-chart-large">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={comparison}
                  layout="vertical"
                  margin={{ left: 20, right: 20 }}
                >
                  <CartesianGrid
                    stroke="#243244"
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    type="number"
                    domain={[0, 100]}
                    stroke="#94a3b8"
                    unit="%"
                  />

                  <YAxis
                    type="category"
                    dataKey="algorithm"
                    width={170}
                    stroke="#94a3b8"
                    tick={{ fontSize: 11 }}
                  />

                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />

                  <Bar
                    dataKey="accuracy"
                    name="Accuracy"
                    fill="#2dd4bf"
                  />

                  <Bar
                    dataKey="f1"
                    name="Macro F1"
                    fill="#818cf8"
                  />

                  <Bar
                    dataKey="species"
                    name="Species accuracy"
                    fill="#38bdf8"
                  />

                </BarChart>
              </ResponsiveContainer>
            </div>

          </section>

          <section className="gp-panel">
            <h2>
              <SlidersHorizontal size={22} />
              Confidence Threshold Optimization
            </h2>

            <div className="cm-metric-grid">

              <div className="cm-metric">
                <span>Confidence threshold</span>
                <strong>
                  {percent(optimized.confidence_threshold)}
                </strong>
              </div>

              <div className="cm-metric">
                <span>Margin threshold</span>
                <strong>
                  {percent(optimized.margin_threshold)}
                </strong>
              </div>

              <div className="cm-metric">
                <span>Configurations tested</span>
                <strong>
                  {thresholds.configurations_tested}
                </strong>
              </div>

              <div className="cm-metric">
                <span>Simulated unknown samples</span>
                <strong>
                  {thresholds.simulated_unknown_samples}
                </strong>
              </div>

            </div>

            <div className={
              thresholds.constraints_satisfied
                ? "cm-success"
                : "cm-warning"
            }>
              {thresholds.constraints_satisfied
                ? <CheckCircle size={21} />
                : <AlertTriangle size={21} />
              }

              <span>
                {thresholds.constraints_satisfied
                  ? "Provisional validation constraints satisfied."
                  : "Unknown recognition constraints not satisfied. Deployment blocked."
                }
              </span>
            </div>

            <div className="cm-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={thresholdComparison}>
                  <CartesianGrid
                    stroke="#243244"
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    dataKey="metric"
                    stroke="#94a3b8"
                    tick={{ fontSize: 10 }}
                  />

                  <YAxis
                    domain={[0, 100]}
                    unit="%"
                    stroke="#94a3b8"
                  />

                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend />

                  <Bar
                    dataKey="before"
                    name="Before optimization"
                    fill="#64748b"
                  />

                  <Bar
                    dataKey="after"
                    name="After optimization"
                    fill="#2dd4bf"
                  />

                </BarChart>
              </ResponsiveContainer>
            </div>

            <p className="cm-muted">
              Unknown recognition metrics are based on
              leave-one-species-out simulation, not
              independent unfamiliar species testing.
            </p>

          </section>

          <section className="gp-panel">
            <h2>
              <FlaskConical size={22} />
              Experimental Prediction Lab
            </h2>

            <p className="cm-muted">
              Test the Version 2.0 candidate without
              replacing the default model.
            </p>

            <div className="cm-prediction-grid">

              <div>
                <label className="cm-upload">
                  <Upload size={32} />

                  <strong>
                    Upload wildlife {modality}
                  </strong>

                  <span>Maximum 50 MB</span>

                  <input
                    key={modality}
                    type="file"
                    disabled={predicting}
                    accept={
                      modality === "image"
                        ? ".jpg,.jpeg,.png,.webp"
                        : ".wav,.mp3,.flac,.ogg"
                    }
                    onChange={selectFile}
                  />
                </label>

                {file && (
                  <div className="cm-preview">

                    <p>{file.name}</p>

                    {modality === "image" && preview && (
                      <img
                        src={preview}
                        alt="Wildlife observation"
                      />
                    )}

                    {modality === "audio" && preview && (
                      <audio controls src={preview} />
                    )}

                  </div>
                )}

                <button
                  className="cm-predict-button"
                  disabled={!file || predicting}
                  onClick={predict}
                >
                  {predicting
                    ? <RefreshCw className="gp-spin" size={18} />
                    : <Brain size={18} />
                  }

                  {predicting
                    ? "Analyzing observation..."
                    : "Run V2 Prediction"
                  }
                </button>

              </div>

              <div className="cm-result">

                {!result && (
                  <div className="cm-empty">
                    <Brain size={50} strokeWidth={1} />

                    <p>
                      Prediction results will appear here.
                    </p>
                  </div>
                )}

                {result && (
                  <>

                    <span className="cm-label">
                      EXPERIMENTAL RESULT
                    </span>

                    <h2>{result.prediction}</h2>

                    <div className="cm-status">
                      {result.status.replaceAll("_", " ")}
                    </div>

                    <div className="cm-details">

                      <div>
                        <span>Candidate species</span>
                        <strong>{result.candidate_species}</strong>
                      </div>

                      <div>
                        <span>Confidence score</span>
                        <strong>{percent(result.confidence)}</strong>
                      </div>

                      <div>
                        <span>Confidence margin</span>
                        <strong>
                          {percent(result.confidence_margin)}
                        </strong>
                      </div>

                      <div>
                        <span>Model version</span>
                        <strong>V{result.model_version}</strong>
                      </div>

                    </div>

                    <h3>Top predictions</h3>

                    {result.top_predictions.map((item) => (
                      <div
                        className="cm-confidence"
                        key={item.species}
                      >
                        <div>
                          <span>{item.species}</span>
                          <strong>{percent(item.confidence)}</strong>
                        </div>

                        <div className="cm-progress">
                          <div
                            style={{
                              width: `${item.confidence * 100}%`
                            }}
                          />
                        </div>

                      </div>
                    ))}

                    {result.warnings?.map((warning) => (
                      <div
                        className="cm-warning"
                        key={warning}
                      >
                        <AlertTriangle size={17} />
                        <span>{warning}</span>
                      </div>
                    ))}

                  </>
                )}

              </div>

            </div>

          </section>

          <div className="cm-warning">
            <ShieldCheck size={24} />

            <div>
              <strong>Scientific deployment safeguards</strong>

              <p>
                Version 2.0 remains experimental.
                All predictions require human review.
                Independent testing is required before
                model promotion.
              </p>
            </div>
          </div>

        </>
      )}

    </div>
  );
}
