
import { useState } from "react";
import axios from "axios";
import {
  FlaskConical,
  Image,
  AudioWaveform,
  Leaf,
  Sparkles,
  LoaderCircle,
  CheckCircle2,
  AlertCircle,
  Database,
  ShieldCheck
} from "lucide-react";

import "./SyntheticLab.css";

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "");

const types = [
  {
    id: "image",
    name: "Synthetic Images",
    description: "Fog, blur, lighting and occlusion",
    icon: Image
  },
  {
    id: "audio",
    name: "Synthetic Acoustics",
    description: "Wildlife signals and environmental noise",
    icon: AudioWaveform
  },
  {
    id: "metadata",
    name: "Ecological Simulation",
    description: "Simulated environmental scenarios",
    icon: Leaf
  }
];

export default function SyntheticLab() {
  const [modality, setModality] = useState("image");
  const [count, setCount] = useState(10);
  const [seed, setSeed] = useState(42);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function generateData(event) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await axios.post(
        `${API}/api/synthetic/generate`,
        {
          modality,
          count: Number(count),
          seed: Number(seed)
        }
      );

      setResult(response.data);

    } catch (err) {
      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : "Generation failed. Check backend connection."
      );

    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="sl-container">

      <header className="sl-header">
        <div className="sl-header-icon">
          <FlaskConical size={30} />
        </div>

        <div>
          <span className="sl-eyebrow">
            BIODISCOVER AI / DATA ENGINEERING
          </span>

          <h1>Synthetic Data Lab</h1>

          <p>
            Generate controlled biodiversity simulations
            for robust AI model development.
          </p>
        </div>
      </header>

      <div className="sl-types">
        {types.map((type) => {
          const Icon = type.icon;

          return (
            <button
              key={type.id}
              type="button"
              disabled={loading}
              className={`sl-type ${
                modality === type.id ? "selected" : ""
              }`}
              onClick={() => {
                setModality(type.id);
                setResult(null);
                setError("");
              }}
            >
              <Icon size={30} />

              <h3>{type.name}</h3>

              <p>{type.description}</p>
            </button>
          );
        })}
      </div>

      <div className="sl-main-grid">

        <form
          className="sl-panel"
          onSubmit={generateData}
        >
          <h2>Generation Configuration</h2>

          <label htmlFor="sl-count">
            Number of samples
          </label>

          <input
            id="sl-count"
            type="number"
            min="1"
            max="100"
            required
            disabled={loading}
            value={count}
            onChange={(e) => setCount(e.target.value)}
          />

          <label htmlFor="sl-seed">
            Random seed
          </label>

          <input
            id="sl-seed"
            type="number"
            min="0"
            max="4294967295"
            required
            disabled={loading}
            value={seed}
            onChange={(e) => setSeed(e.target.value)}
          />

          <div className="sl-info">
            <ShieldCheck size={22} />

            <p>
              Image and audio generation uses training
              data only. Evaluation data remains untouched.
            </p>
          </div>

          <button
            className="sl-generate"
            type="submit"
            disabled={loading}
          >
            {loading ? (
              <LoaderCircle
                size={20}
                className="sl-spin"
              />
            ) : (
              <Sparkles size={20} />
            )}

            {loading
              ? "Generating samples..."
              : "Generate Synthetic Dataset"}
          </button>

          {error && (
            <div className="sl-error">
              <AlertCircle size={20} />
              {error}
            </div>
          )}
        </form>

        <section className="sl-panel">
          <h2>Generation Summary</h2>

          <div className="sl-stat">
            <Database size={24} />
            <div>
              <span>Generated samples</span>
              <strong>
                {result?.generated_count ?? 0}
              </strong>
            </div>
          </div>

          <div className="sl-stat">
            <FlaskConical size={24} />
            <div>
              <span>Current batch modality</span>
              <strong>
                {result?.modality ?? "—"}
              </strong>
            </div>
          </div>

          <div className="sl-stat">
            <ShieldCheck size={24} />
            <div>
              <span>Generation source</span>
              <strong>
                {modality === "metadata"
                  ? "Simulation"
                  : "Training set"}
              </strong>
            </div>
          </div>

          {result && (
            <div className="sl-success">
              <CheckCircle2 size={20} />
              Generation completed successfully
            </div>
          )}
        </section>
      </div>

      {result && (
        <section className="sl-panel sl-results">

          <h2>Generated Dataset</h2>

          <p className="sl-batch">
            Batch ID: {result.batch_id}
          </p>

          <div className="sl-table-wrap">
            <table>
              <thead>
                <tr>
                  <th>No.</th>
                  <th>Label / Habitat</th>
                  <th>Simulation</th>
                  <th>Status</th>
                </tr>
              </thead>

              <tbody>
                {result.samples.map((sample, index) => (
                  <tr key={sample.sample_id}>
                    <td>{index + 1}</td>

                    <td>
                      {sample.label || sample.habitat}
                    </td>

                    <td>
                      {sample.effect ||
                        (sample.noise_type
                          ? `${sample.noise_type} · ${sample.snr_db} dB`
                          : `${sample.temperature_c} °C · ${sample.humidity_percent}% humidity`)}
                    </td>

                    <td>
                      <span className="sl-tag">
                        Synthetic
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="sl-batch">
            Manifest: {result.manifest}
          </p>

          <p className="sl-note">
            Generated samples require quality review
            before model training.
          </p>

        </section>
      )}

    </div>
  );
}
