
import { useEffect, useState } from "react";
import axios from "axios";

import {
  BarChart3,
  Image,
  AudioLines,
  Download,
  AlertTriangle,
  CheckCircle,
  RefreshCw,
  FlaskConical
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
import "./ModelEvaluation.css";

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "/api/evaluation");

const percent = value =>
  value == null
    ? "N/A"
    : `${(value * 100).toFixed(2)}%`;

function Metric({ title, value, description, color }) {
  return (
    <div className="gp-metric">
      <span>{title}</span>

      <strong style={{ color: color || "#2dd4bf" }}>
        {percent(value)}
      </strong>

      <small className="gp-muted">
        {description}
      </small>
    </div>
  );
}

function ConfusionMatrix({ model }) {

  const maximum = Math.max(
    1,
    ...model.confusion_matrix.flat()
  );

  return (
    <section className="gp-panel">

      <h2>Confusion Matrix</h2>

      <p className="gp-muted">
        Rows represent actual classes.
        Columns represent predicted candidates.
      </p>

      <div className="gp-table-wrap">

        <table className="ev-matrix">

          <thead>
            <tr>
              <th>Actual / Predicted</th>

              {model.classes.map(name => (
                <th key={name}>
                  {name.replaceAll("_", " ")}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>

            {model.confusion_matrix.map((row, i) => (

              <tr key={i}>

                <th>
                  {model.classes[i].replaceAll("_", " ")}
                </th>

                {row.map((value, j) => (

                  <td
                    key={j}
                    title={
                      `${model.classes[i]} → ` +
                      `${model.classes[j]}: ${value}`
                    }
                    style={{
                      background: value === 0
                        ? "#142134"
                        : i === j
                          ? `rgba(20,184,166,${
                              0.15 + value / maximum * 0.8
                            })`
                          : `rgba(239,68,68,${
                              0.15 + value / maximum * 0.8
                            })`
                    }}
                  >
                    {value}
                  </td>

                ))}

              </tr>

            ))}

          </tbody>

        </table>

      </div>

      <div className="ev-legend">
        <span>
          <i style={{ background: "#14b8a6" }} />
          Correct classification
        </span>

        <span>
          <i style={{ background: "#ef4444" }} />
          Incorrect classification
        </span>
      </div>

    </section>
  );
}

export default function ModelEvaluation() {

  const [data, setData] = useState(null);
  const [modality, setModality] = useState("image");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadEvaluation() {

    setLoading(true);
    setError("");

    try {

      const response = await axios.get(
        `${API}/summary`
      );

      setData(response.data);

    } catch (err) {

      setError(
        typeof err.response?.data?.detail === "string"
          ? err.response.data.detail
          : "Unable to load evaluation reports."
      );

    } finally {

      setLoading(false);

    }
  }

  useEffect(() => {
    loadEvaluation();
  }, []);

  const model = data?.[modality];

  const comparison = data
    ? [
        ["Accuracy", "accuracy"],
        ["Precision", "precision"],
        ["Recall", "recall"],
        ["F1-score", "f1_score"],
        ["Species accuracy", "species_candidate_accuracy"]
      ].map(([name, key]) => ({
        name,
        Image: data.image[key] * 100,
        Audio: data.audio[key] * 100
      }))
    : [];

  const openSetMetrics = model
    ? [
        {
          name: "Known species recognition",
          value: model.known_species_recognition_rate
        },
        {
          name: "Known species acceptance",
          value: model.known_species_acceptance_rate
        },
        {
          name: "Unknown rejection",
          value: model.unknown_rejection_rate
        },
        {
          name: "Unknown false acceptance",
          value: model.unknown_false_acceptance_rate
        },
        {
          name: "Environmental noise rejection",
          value: model.noise_rejection_rate
        },
        {
          name: "Noise false species recognition",
          value: model.noise_false_species_rate
        }
      ]
    : [];

  return (
    <div className="gp-page">

      <section className="gp-hero">

        <div>

          <span className="gp-eyebrow">
            <BarChart3 size={16} />
            PERFORMANCE INTELLIGENCE
          </span>

          <h1>Model Evaluation</h1>

          <p>
            Independent model testing, open-set recognition
            analysis and scientific performance reporting.
          </p>

        </div>

        <div className="gp-hero-icon">
          <BarChart3 size={90} strokeWidth={1} />
        </div>

      </section>

      <section className="gp-panel ev-toolbar">

        <div className="ev-actions">

          <button
            className={`gp-button ${
              modality === "image" ? "ev-active" : ""
            }`}
            onClick={() => setModality("image")}
          >
            <Image size={18} /> Image Model
          </button>

          <button
            className={`gp-button ${
              modality === "audio" ? "ev-active" : ""
            }`}
            onClick={() => setModality("audio")}
          >
            <AudioLines size={18} /> Audio Model
          </button>

        </div>

        <button
          className="gp-button"
          onClick={loadEvaluation}
          disabled={loading}
        >
          <RefreshCw size={16} /> Refresh Reports
        </button>

      </section>

      {loading && (
        <section className="gp-panel gp-loading">
          <RefreshCw size={35} className="gp-spin" />
          <p>Loading evaluation reports...</p>
        </section>
      )}

      {error && (
        <div className="gp-disclaimer">
          <AlertTriangle size={22} />
          <p>{error}</p>
        </div>
      )}

      {!loading && !error && model && (

        <>

          <section className="gp-panel">

            <div className="ev-toolbar">

              <div>
                <h2>
                  {modality === "image"
                    ? "Image Recognition"
                    : "Audio Recognition"}
                </h2>

                <p className="gp-muted">
                  {model.algorithm} · Version {model.model_version}
                </p>
              </div>

              <span className="gp-status">
                Independent test results
              </span>

            </div>

            <div className="gp-performance">

              <div>
                <span>Test samples</span>
                <strong>{model.test_samples}</strong>
              </div>

              <div>
                <span>Known species samples</span>
                <strong>{model.species_samples}</strong>
              </div>

              <div>
                <span>Unknown samples</span>
                <strong>{model.unknown_samples}</strong>
              </div>

              <div>
                <span>Noise samples</span>
                <strong>{model.noise_samples}</strong>
              </div>

            </div>

          </section>

          <div className="gp-metrics">

            <Metric
              title="Candidate Accuracy"
              value={model.accuracy}
              description="Before confidence rejection"
            />

            <Metric
              title="Macro Precision"
              value={model.precision}
              description="Class-balanced precision"
            />

            <Metric
              title="Macro Recall"
              value={model.recall}
              description="Class-balanced recall"
            />

            <Metric
              title="Macro F1-score"
              value={model.f1_score}
              description="Balanced classification score"
            />

          </div>

          {model.known_species_recognition_rate < 0.5 && (

            <div className="ev-warning">

              <AlertTriangle size={26} />

              <div>

                <strong>
                  Model Improvement Required
                </strong>

                <p>
                  Correct known species recognition is{" "}
                  {percent(model.known_species_recognition_rate)}.
                  Candidate accuracy alone does not represent
                  reliable species recognition.
                </p>

                <p>
                  Review training data, feature quality and
                  confidence thresholds using validation data.
                </p>

              </div>

            </div>

          )}

          <section className="gp-panel">

            <h2>Image vs Audio Performance</h2>

            <p className="gp-muted">
              Candidate classification metrics before rejection.
              Audio includes environmental noise samples.
            </p>

            <ResponsiveContainer width="100%" height={320}>

              <BarChart data={comparison}>

                <CartesianGrid
                  stroke="#26394c"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="name"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                />

                <YAxis
                  domain={[0, 100]}
                  tick={{ fill: "#94a3b8" }}
                  unit="%"
                />

                <Tooltip
                  contentStyle={{
                    background: "#142134",
                    border: "1px solid #334155",
                    borderRadius: 10
                  }}
                  formatter={value =>
                    `${Number(value).toFixed(2)}%`
                  }
                />

                <Legend />

                <Bar
                  dataKey="Image"
                  fill="#2dd4bf"
                  radius={[5, 5, 0, 0]}
                />

                <Bar
                  dataKey="Audio"
                  fill="#818cf8"
                  radius={[5, 5, 0, 0]}
                />

              </BarChart>

            </ResponsiveContainer>

          </section>

          <ConfusionMatrix model={model} />

          <section className="gp-panel">

            <h2>Open-set Recognition Analysis</h2>

            <p className="gp-muted">
              Performance after confidence and margin checks.
            </p>

            <div className="ev-open-grid">

              {openSetMetrics.map(item => (

                <div className="ev-open-card" key={item.name}>

                  <div className="ev-toolbar">

                    <span>{item.name}</span>

                    <strong>
                      {percent(item.value)}
                    </strong>

                  </div>

                  <div className="ev-progress">

                    <div style={{
                      width: `${(item.value ?? 0) * 100}%`,
                      background:
                        item.name.includes("false")
                          ? "#f59e0b"
                          : "#2dd4bf"
                    }} />

                  </div>

                </div>

              ))}

            </div>

            <div className="gp-performance">

              <div>
                <span>Confidence threshold</span>
                <strong>
                  {percent(model.confidence_threshold)}
                </strong>
              </div>

              <div>
                <span>Margin threshold</span>
                <strong>
                  {percent(model.margin_threshold)}
                </strong>
              </div>

              <div>
                <span>Accepted species accuracy</span>
                <strong>
                  {percent(model.accepted_species_accuracy)}
                </strong>
              </div>

            </div>

          </section>

          <section className="gp-panel">

            <h2>Species-wise Classification Report</h2>

            <div className="gp-table-wrap">

              <table className="gp-table">

                <thead>
                  <tr>
                    <th>Species</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-score</th>
                    <th>Samples</th>
                  </tr>
                </thead>

                <tbody>

                  {model.classes.map(name => {

                    const item =
                      model.classification_report[name];

                    return (

                      <tr key={name}>

                        <td>
                          {name.replaceAll("_", " ")}
                        </td>

                        <td>{percent(item.precision)}</td>
                        <td>{percent(item.recall)}</td>
                        <td>{percent(item["f1-score"])}</td>
                        <td>{item.support}</td>

                      </tr>

                    );
                  })}

                </tbody>

              </table>

            </div>

          </section>

          <section className="gp-panel">

            <div className="ev-toolbar">

              <h2>
                <FlaskConical size={20} />
                Multimodal Fusion Tests
              </h2>

              <span className="gp-status">
                Simulated logic tests
              </span>

            </div>

            <div className="gp-performance">

              <div>
                <span>Total tests</span>
                <strong>{data.fusion.total_tests}</strong>
              </div>

              <div>
                <span>Passed</span>
                <strong>{data.fusion.passed}</strong>
              </div>

              <div>
                <span>Failed</span>
                <strong>{data.fusion.failed}</strong>
              </div>

              <div>
                <span>Pass rate</span>
                <strong>
                  {percent(data.fusion.pass_rate)}
                </strong>
              </div>

            </div>

            <div className="gp-table-wrap">

              <table className="gp-table">

                <thead>
                  <tr>
                    <th>Test case</th>
                    <th>Expected</th>
                    <th>Actual</th>
                    <th>Result</th>
                  </tr>
                </thead>

                <tbody>

                  {data.fusion.test_cases.map(item => (

                    <tr key={item.test_case}>

                      <td>{item.test_case}</td>

                      <td>
                        {item.expected.replaceAll("_", " ")}
                      </td>

                      <td>
                        {item.actual.replaceAll("_", " ")}
                      </td>

                      <td style={{
                        color: item.passed
                          ? "#2dd4bf"
                          : "#ef4444"
                      }}>
                        {item.passed
                          ? <CheckCircle size={18} />
                          : <AlertTriangle size={18} />}

                        {" "}
                        {item.passed ? "Passed" : "Failed"}
                      </td>

                    </tr>

                  ))}

                </tbody>

              </table>

            </div>

            <p className="gp-muted">
              {data.fusion.limitation}
            </p>

          </section>

          <section className="gp-panel">

            <h2>Download Evaluation Reports</h2>

            <div className="ev-actions">

              {[
                ["summary", "Full Report"],
                [modality, "Model Report"],
                [`${modality}-test`, "Test Predictions"],
                [`${modality}-unknown`, "Unknown Predictions"],
                ["fusion", "Fusion Tests"]
              ].map(([key, name]) => (

                <a
                  className="gp-button"
                  key={key}
                  href={`${API}/download/${key}`}
                >
                  <Download size={16} />
                  {name}
                </a>

              ))}

            </div>

            <p className="gp-muted">
              Evaluated: {
                new Date(model.evaluated_at).toLocaleString()
              }
            </p>

          </section>

          <div className="gp-disclaimer">

            <AlertTriangle size={22} />

            <p>
              Baseline research prototype. Small test datasets
              limit generalization. Confidence scores are not
              calibrated probabilities. Fusion logic tests do
              not establish real-world multimodal accuracy.
            </p>

          </div>

        </>

      )}

    </div>
  );
}
