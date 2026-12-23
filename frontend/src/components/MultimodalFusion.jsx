import { useState, useEffect } from "react";
import axios from "axios";

import {
  Image,
  AudioLines,
  Brain,
  Network,
  Upload,
  AlertTriangle,
  CheckCircle,
  RefreshCw,
  X
} from "lucide-react";

import "./GhostPopulation.css";

const API = `${(import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "")}/api/fusion`;
const EMPTY_CONTEXT = { state: "", habitat: "", season: "", latitude: "", longitude: "" };
const fieldStyle = { width: "100%", boxSizing: "border-box", background: "#091321", color: "#e2e8f0", border: "1px solid #304157", borderRadius: 9, padding: 12, marginTop: 8 };

const percent = value =>
  value == null
    ? "N/A"
    : `${(value * 100).toFixed(1)}%`;

const label = value =>
  String(value || "").replaceAll("_", " ");

function UploadCard({ modality, file, onChange, disabled }) {

  const [preview, setPreview] = useState("");

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  const isImage = modality === "image";
  const Icon = isImage ? Image : AudioLines;

  return (
    <section className="gp-panel">

      <div className="gp-section-heading">
        <h2>
          {isImage ? "Visual Evidence" : "Acoustic Evidence"}
        </h2>

        {file && (
          <button
            className="gp-button"
            disabled={disabled}
            onClick={() => onChange(null)}
          >
            <X size={16} /> Remove
          </button>
        )}
      </div>

      <p className="gp-muted">
        {isImage
          ? "Wildlife image or camera-trap observation"
          : "Wildlife acoustic recording"}
      </p>

      {!file ? (
        <label style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 16,
          padding: 40,
          border: "2px dashed #304157",
          borderRadius: 14,
          cursor: disabled ? "default" : "pointer"
        }}>

          <Icon size={48} color="#2dd4bf" />

          <strong>Select {modality} file</strong>

          <small className="gp-muted">
            {isImage
              ? "JPG, JPEG, PNG, WEBP"
              : "WAV, MP3, FLAC, OGG"}
            {" · Max 50 MB"}
          </small>

          <input
            type="file"
            disabled={disabled}
            accept={
              isImage
                ? ".jpg,.jpeg,.png,.webp"
                : ".wav,.mp3,.flac,.ogg"
            }
            style={{ display: "none" }}
            onChange={e =>
              onChange(e.target.files?.[0] || null)
            }
          />

          <span className="gp-button">
            <Upload size={16} /> Browse file
          </span>

        </label>
      ) : (
        <div>
          {isImage ? (
            <img
              src={preview}
              alt="Uploaded wildlife observation"
              style={{
                width: "100%",
                height: 250,
                objectFit: "contain",
                background: "#091321",
                borderRadius: 12
              }}
            />
          ) : (
            <div style={{
              background: "#091321",
              borderRadius: 12,
              padding: 30,
              textAlign: "center"
            }}>
              <AudioLines size={65} color="#818cf8" />

              <audio
                src={preview}
                controls
                style={{
                  width: "100%",
                  marginTop: 20
                }}
              />
            </div>
          )}

          <p style={{ marginTop: 12, overflowWrap: "anywhere" }}>
            {file.name}
          </p>

          <small className="gp-muted">
            {(file.size / 1024 / 1024).toFixed(2)} MB
          </small>
        </div>
      )}
    </section>
  );
}

export default function MultimodalFusion() {

  const [context, setContext] = useState(EMPTY_CONTEXT);
  const [image, setImage] = useState(null);
  const [audio, setAudio] = useState(null);

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function updateFile(setter, file) {

    setResult(null);
    setError("");

    if (file && file.size > 50 * 1024 * 1024) {
      setError("Maximum file size is 50 MB.");
      return;
    }

    setter(file);
  }

  async function analyze() {

    if (!image && !audio) {
      setError("Upload at least one image or audio file.");
      return;
    }

    const lat = context.latitude.trim(), lon = context.longitude.trim();
    if (Boolean(lat) !== Boolean(lon) || (lat && (!Number.isFinite(Number(lat)) || Math.abs(Number(lat)) > 90 || !Number.isFinite(Number(lon)) || Math.abs(Number(lon)) > 180))) {
      setError("Enter both valid coordinates (latitude -90 to 90, longitude -180 to 180).");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);

    const form = new FormData();

    if (image) form.append("image", image);
    if (audio) form.append("audio", audio);
    Object.entries(context).forEach(([key, value]) => {
      if (value.trim()) form.append(key, value.trim());
    });

    try {

      const response = await axios.post(
        `${API}/analyze`,
        form
      );

      setResult(response.data);

    } catch (err) {

      setError(
        typeof err.response?.data?.detail === "string"
          ? err.response.data.detail
          : "Unable to analyze multimodal evidence."
      );

    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setContext(EMPTY_CONTEXT);
    setImage(null);
    setAudio(null);
    setResult(null);
    setError("");
  }

  const statusColor =
    result?.status === "known_species"
      ? "#2dd4bf"
      : result?.status === "environmental_noise"
        ? "#94a3b8"
        : "#f59e0b";

  return (
    <div className="gp-page">

      <section className="gp-hero">
        <div>
          <span className="gp-eyebrow">
            <Network size={16} />
            MULTIMODAL INTELLIGENCE
          </span>

          <h1>Multimodal AI Fusion</h1>

          <p>
            Combine visual, acoustic and ecological evidence to
            recognize wildlife, identify unfamiliar
            patterns and resolve conflicting predictions.
          </p>
        </div>

        <div className="gp-hero-icon">
          <Network size={90} strokeWidth={1} />
        </div>
      </section>

      <div className="gp-chart-grid">

        <UploadCard
          modality="image"
          file={image}
          disabled={loading}
          onChange={file => updateFile(setImage, file)}
        />

        <UploadCard
          modality="audio"
          file={audio}
          disabled={loading}
          onChange={file => updateFile(setAudio, file)}
        />

      </div>

      <section className="gp-panel">
        <span className="gp-eyebrow">ECOLOGICAL INTELLIGENCE</span>
        <h2>Observation Context (optional)</h2>
        <p className="gp-muted">Compare a recognized candidate with local GBIF occurrence records. Leave unknown fields blank.</p>
        <div style={{display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 16, marginTop: 20}}>
          {Object.entries({state: "State", habitat: "Habitat", season: "Season", latitude: "Latitude", longitude: "Longitude"}).map(([key, name]) => (
            <label key={key}>{name}
              <input style={fieldStyle} disabled={loading} value={context[key]}
                maxLength={key === "season" ? 50 : 100}
                placeholder={{state:"Tamil Nadu", habitat:"Forest", season:"Winter", latitude:"11.41", longitude:"76.70"}[key]}
                onChange={e => { setContext(old => ({...old, [key]: e.target.value})); setResult(null); setError(""); }} />
            </label>
          ))}
        </div>
        <p className="gp-muted" style={{marginTop:16}}>Coordinates are optional but must be supplied together. Missing records do not establish species absence.</p>
      </section>

      <section className="gp-panel">

        <div className="gp-section-heading">

          <div>
            <h2>Evidence Analysis</h2>

            <p className="gp-muted">
              Use related image and audio observations
              when cross-modal confirmation is required.
              Single-modality analysis is also supported.
            </p>
          </div>

          <button
            className="gp-button"
            onClick={reset}
            disabled={loading}
          >
            <RefreshCw size={16} /> Reset
          </button>

        </div>

        <button
          className="gp-button"
          onClick={analyze}
          disabled={loading || (!image && !audio)}
          style={{
            width: "100%",
            padding: 16,
            fontSize: 15,
            opacity: loading || (!image && !audio)
              ? 0.5 : 1
          }}
        >
          <Brain size={22} />

          {loading
            ? "Analyzing biological evidence..."
            : "Analyze Multimodal Evidence"}
        </button>

      </section>

      {loading && (
        <section className="gp-panel gp-loading">
          <Network size={45} className="gp-spin" />
          <h2>Processing evidence...</h2>
          <p>Running recognition and fusion models.</p>
        </section>
      )}

      {error && (
        <div className="gp-disclaimer">
          <AlertTriangle size={22} />
          <p>{error}</p>
        </div>
      )}

      {result && (
        <>

          <section className="gp-panel">

            <span className="gp-eyebrow">
              FUSION RESULT
            </span>

            <h1 style={{
              color: statusColor,
              margin: "18px 0",
              fontSize: 30
            }}>
              {result.prediction}
            </h1>

            <div className="gp-performance">

              <div>
                <span>Recognition status</span>
                <strong style={{
                  color: statusColor,
                  textTransform: "capitalize"
                }}>
                  {label(result.status)}
                </strong>
              </div>

              <div>
                <span>Model confidence score</span>
                <strong>
                  {percent(result.confidence)}
                </strong>
              </div>

              <div>
                <span>Fusion mode</span>
                <strong>
                  {label(result.fusion_mode)}
                </strong>
              </div>

            </div>

            <div style={{
              background: "#142134",
              borderRadius: 12,
              padding: 20,
              marginTop: 20
            }}>
              <h2>AI Decision Explanation</h2>

              <p style={{
                lineHeight: 1.8,
                color: "#cbd5e1"
              }}>
                {result.explanation}
              </p>
            </div>

          </section>

          {result.ecological_context && (
            <section className="gp-panel">
              <span className="gp-eyebrow">ECOLOGICAL EVIDENCE</span>
              <h2>Occurrence reference analysis</h2>
              <div className="gp-performance">
                <div><span>Context status</span><strong>{label(result.ecological_context.status)}</strong></div>
                <div><span>Reference records</span><strong>{["not_requested", "identity_unresolved", "reference_unavailable"].includes(result.ecological_context.status) ? "N/A" : result.ecological_context.reference_records}</strong></div>
                <div><span>Investigation priority</span><strong>{label(result.investigation_priority)}</strong></div>
              </div>
              {Object.keys(result.ecological_context.context || {}).length > 0 && <p className="gp-muted">Submitted context: {Object.entries(result.ecological_context.context).map(([key,value]) => `${label(key)}: ${value}`).join(" · ")}</p>}
              <div className="gp-performance">
                {Object.entries(result.ecological_context.matching_records || {}).map(([key, count]) => (
                  <div key={key}><span>{label(key)}</span><strong>{count}</strong></div>
                ))}
              </div>
              {result.ecological_context.matching_counts_are_independent && <p className="gp-muted">Matching counts are independent, not a joint habitat/location match.</p>}
              <p className="gp-muted">{result.ecological_context.limitation}</p>
              <p className="gp-muted">{result.confidence_note}</p>
            </section>
          )}

          <section className="gp-panel">

            <h2>Individual Model Evidence</h2>

            <p className="gp-muted">
              Independent predictions contributing
              to the final decision.
            </p>

            <div className="gp-chart-grid">

              {Object.entries(result.evidence || {}).map(
                ([modality, evidence]) => {

                  const Icon = modality === "image"
                    ? Image : AudioLines;

                  return (
                    <div
                      className="gp-panel"
                      key={modality}
                    >

                      <Icon size={28} color="#2dd4bf" />

                      <h2 style={{
                        marginTop: 12,
                        textTransform: "capitalize"
                      }}>
                        {modality} model
                      </h2>

                      <p className="gp-muted">
                        {evidence.filename}
                      </p>

                      <h2>{evidence.prediction}</h2>

                      <span className="gp-status">
                        {label(evidence.status)}
                      </span>

                      <div style={{ margin: "20px 0" }}>

                        <p>
                          Model confidence: {
                            percent(evidence.confidence)
                          }
                        </p>

                        <div
                          className="gp-progress"
                          style={{ marginTop: 10 }}
                        >
                          <div style={{
                            width: `${
                              (evidence.confidence || 0) * 100
                            }%`
                          }} />
                        </div>

                      </div>

                      <p className="gp-muted">
                        Candidate species: {
                          evidence.candidate_species || "N/A"
                        }
                      </p>

                      <p className="gp-muted">
                        Confidence margin: {
                          percent(evidence.confidence_margin)
                        }
                      </p>

                      <p className="gp-muted">
                        Model version: {
                          evidence.model_version || "N/A"
                        }
                      </p>

                    </div>
                  );
                }
              )}

            </div>

          </section>

          <section className="gp-panel">

            <h2>Scientific Review</h2>

            <div style={{
              display: "flex",
              alignItems: "center",
              gap: 15,
              color: statusColor,
              padding: "15px 0"
            }}>

              {result.review_required
                ? <AlertTriangle size={32} />
                : <CheckCircle size={32} />
              }

              <strong>
                {result.review_required
                  ? "Scientific investigation required"
                  : "Known species candidate identified"}
              </strong>

            </div>

            <p className="gp-muted">
              Algorithm: {result.algorithm}
            </p>

            <p className="gp-muted">
              Modalities: {
                result.modalities_used?.join(", ")
              }
            </p>

          </section>

        </>
      )}

      <div className="gp-disclaimer">
        <AlertTriangle size={20} />

        <p>
          AI recognition is probabilistic. Model agreement
          does not guarantee species identity. Unfamiliar
          or conflicting observations require expert review.
        </p>
      </div>

    </div>
  );
}
