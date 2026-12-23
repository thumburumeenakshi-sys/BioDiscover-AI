
import { useState, useEffect } from "react";
import axios from "axios";

import {
  BrainCircuit,
  Image,
  AudioWaveform,
  UploadCloud,
  ScanLine,
  LoaderCircle
} from "lucide-react";

import "./ModelTraining.css";

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "");

export default function ModelTraining() {

  const [models, setModels] = useState([]);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    axios.get(`${API}/api/models/metrics`)
      .then(res => setModels(res.data.models))
      .catch(() => setError("Unable to load model metrics"));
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

  async function predict() {

    if (!file) return;

    setLoading(true);
    setError("");
    setResult(null);

    const data = new FormData();
    data.append("file", file);

    try {

      const response = await axios.post(
        `${API}/api/predict/`,
        data
      );

      setResult(response.data);

    } catch (err) {

      setError(
        err.response?.data?.detail ||
        "Prediction failed"
      );

    } finally {
      setLoading(false);
    }
  }

  return (

    <div className="mt-container">

      <header className="mt-header">

        <BrainCircuit size={42} />

        <div>
          <small>BIODISCOVER AI / INTELLIGENCE</small>
          <h1>AI Model Training</h1>
          <p>
            Trained biodiversity models and live
            species recognition.
          </p>
        </div>

      </header>

      <div className="mt-grid">

        {models.map(model => (

          <section
            className="mt-panel"
            key={model.modality}
          >

            {model.modality === "image"
              ? <Image size={30} />
              : <AudioWaveform size={30} />}

            <h2>
              {model.modality === "image"
                ? "Visual Intelligence"
                : "Acoustic Intelligence"}
            </h2>

            <p>
              {model.algorithm} · V{model.version}
            </p>

            <div className="mt-accuracy">
              {(model.accuracy * 100).toFixed(2)}%
            </div>

            <p>Validation accuracy</p>

            <div className="mt-track">
              <div style={{
                width: `${model.accuracy * 100}%`
              }} />
            </div>

            <div className="mt-metrics">

              <div>
                <span>Precision</span>
                <strong>
                  {(model.precision * 100).toFixed(1)}%
                </strong>
              </div>

              <div>
                <span>Recall</span>
                <strong>
                  {(model.recall * 100).toFixed(1)}%
                </strong>
              </div>

              <div>
                <span>F1 Score</span>
                <strong>
                  {(model.f1_score * 100).toFixed(1)}%
                </strong>
              </div>

              <div>
                <span>Training samples</span>
                <strong>{model.training_samples}</strong>
              </div>

            </div>

            <p>
              {model.classes.length} classes ·
              {" "}{model.feature_count} features
            </p>

          </section>

        ))}

      </div>

      <section className="mt-panel">

        <h2>Live Species Recognition</h2>

        <label className="mt-upload">

          <UploadCloud size={38} />

          <strong>
            {file ? file.name : "Upload wildlife image or audio"}
          </strong>

          <p>JPG, PNG, WEBP, WAV, MP3, FLAC, OGG</p>

          <input
            type="file"
            accept=".jpg,.jpeg,.png,.webp,.wav,.mp3,.flac,.ogg"
            disabled={loading}
            onChange={e => {
              setFile(e.target.files[0] || null);
              setResult(null);
              setError("");
            }}
          />

        </label>

        {preview && file && (

          /\.(jpg|jpeg|png|webp)$/i.test(file.name)

            ? <img
                className="mt-preview"
                src={preview}
                alt="Uploaded wildlife"
              />

            : <audio controls src={preview} />

        )}

        <button
          className="mt-button"
          disabled={!file || loading}
          onClick={predict}
        >

          {loading
            ? <LoaderCircle className="mt-spin" />
            : <ScanLine />}

          {loading
            ? "Analyzing observation..."
            : "Analyze Species"}

        </button>

        {error && (
          <p className="mt-error">{error}</p>
        )}

      </section>

      {result && (

        <section className="mt-panel">

          <small className="mt-status">
            {result.status.replaceAll("_", " ").toUpperCase()}
          </small>

          <h1>{result.prediction}</h1>

          <p>
            Top candidate: {result.candidate_species}
          </p>

          <div className="mt-accuracy">
            {(result.confidence * 100).toFixed(2)}%
          </div>

          <p>Model confidence score</p>

          <div className="mt-track">
            <div style={{
              width: `${result.confidence * 100}%`
            }} />
          </div>

          <h3>Candidate Species</h3>

          {result.top_predictions.map(item => (

            <div
              className="mt-candidate"
              key={item.species}
            >

              <div className="mt-candidate-label">

                <span>{item.species}</span>

                <strong>
                  {(item.confidence * 100).toFixed(2)}%
                </strong>

              </div>

              <div className="mt-track">
                <div style={{
                  width: `${item.confidence * 100}%`
                }} />
              </div>

            </div>

          ))}

          {result.review_required && (

            <div className="mt-warning">
              Scientific review required.
              This observation cannot be confidently
              assigned to a known species.
            </div>

          )}

          <p>
            Model version: {result.model_version}
            {" · "}
            Threshold: {result.threshold * 100}%
          </p>

        </section>

      )}

    </div>
  );
}
