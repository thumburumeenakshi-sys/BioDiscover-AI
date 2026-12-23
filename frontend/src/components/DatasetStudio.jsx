
import { useState, useRef, useEffect } from "react";
import axios from "axios";

import {
  Database,
  UploadCloud,
  Image,
  AudioLines,
  FileSpreadsheet,
  ScanSearch,
  SlidersHorizontal,
  Layers,
  Activity,
  CheckCircle2,
  AlertCircle,
  Loader2,
  X
} from "lucide-react";

import "./DatasetStudio.css";

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "");

export default function DatasetStudio() {
  const inputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dataset, setDataset] = useState(null);
  const [results, setResults] = useState({});
  const [spectrogram, setSpectrogram] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  const type = dataset?.analysis?.type;

  async function uploadFile(selectedFile) {
    if (!selectedFile || busy) return;

    setError("");

    const extension = selectedFile.name
      .split(".")
      .pop()
      .toLowerCase();

    const allowed = [
      "jpg", "jpeg", "png", "webp",
      "wav", "mp3", "flac", "ogg", "csv"
    ];

    if (!allowed.includes(extension)) {
      setError("Unsupported file format.");
      return;
    }

    if (selectedFile.size > 50 * 1024 * 1024) {
      setError("File exceeds the 50 MB limit.");
      return;
    }

    setFile(selectedFile);
    setDataset(null);
    setResults({});
    setSpectrogram("");
    setBusy("upload");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await axios.post(
        `${API}/api/datasets/upload`,
        formData
      );

      setDataset(response.data);

    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Upload failed. Check backend connection."
      );
    } finally {
      setBusy("");
    }
  }

  async function processDataset(action) {
    if (!dataset || busy) return;

    setBusy(action);
    setError("");

    try {
      const response = await axios.post(
        `${API}/api/datasets/${dataset.dataset_id}/${action}`
      );

      setResults(previous => ({
        ...previous,
        [action]: response.data.result
      }));

      if (action === "spectrogram") {
        setSpectrogram(
          `${API}${response.data.spectrogram_url}?t=${Date.now()}`
        );
      }

    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Dataset processing failed."
      );
    } finally {
      setBusy("");
    }
  }

  function clearDataset() {
    setFile(null);
    setDataset(null);
    setResults({});
    setSpectrogram("");
    setError("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  const tools = [
    {
      id: "optimize",
      title: "Optimize Dataset",
      description: "Improve data quality and consistency",
      icon: SlidersHorizontal,
      enabled: Boolean(dataset)
    },
    {
      id: "augment",
      title: "Augment Dataset",
      description: "Generate additional training variations",
      icon: Layers,
      enabled: type === "image" || type === "audio"
    },
    {
      id: "spectrogram",
      title: "Generate Spectrogram",
      description: "Visualize wildlife acoustic patterns",
      icon: Activity,
      enabled: type === "audio"
    }
  ];

  return (
    <div className="ds-page">

      <header className="ds-header">
        <div className="ds-heading-icon">
          <Database size={28} />
        </div>

        <div>
          <span className="ds-eyebrow">
            MULTIMODAL DATA WORKSPACE
          </span>

          <h1>Dataset Studio</h1>

          <p>
            Prepare high-quality biodiversity data
            for intelligent species discovery.
          </p>
        </div>
      </header>

      <div className="ds-modalities">

        <div className="ds-modality">
          <Image />
          <h3>Visual Data</h3>
          <p>Wildlife and camera-trap imagery</p>
        </div>

        <div className="ds-modality">
          <AudioLines />
          <h3>Acoustic Data</h3>
          <p>Wildlife calls and environmental sounds</p>
        </div>

        <div className="ds-modality">
          <FileSpreadsheet />
          <h3>Ecological Data</h3>
          <p>Species records and metadata</p>
        </div>

      </div>

      <input
        ref={inputRef}
        type="file"
        hidden
        accept=".jpg,.jpeg,.png,.webp,.wav,.mp3,.flac,.ogg,.csv"
        onChange={event => {
          uploadFile(event.target.files[0]);
          event.target.value = "";
        }}
      />

      <div
        className={`ds-upload ${dragging ? "ds-dragging" : ""}`}
        onDragOver={event => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={event => {
          event.preventDefault();
          setDragging(false);
          uploadFile(event.dataTransfer.files[0]);
        }}
      >

        {busy === "upload" ? (
          <Loader2 className="ds-spin" size={42} />
        ) : (
          <UploadCloud size={42} />
        )}

        <h2>
          {busy === "upload"
            ? "Analyzing your dataset..."
            : "Drag & drop your dataset"}
        </h2>

        <p>
          Upload wildlife images, audio recordings
          or ecological CSV files.
        </p>

        <button
          className="ds-primary"
          disabled={Boolean(busy)}
          onClick={() => inputRef.current.click()}
        >
          Browse Files
        </button>

        <small>Maximum file size: 50 MB</small>

      </div>

      {error && (
        <div className="ds-error" role="alert">
          <AlertCircle size={20} />
          {error}
        </div>
      )}

      {dataset && (
        <section className="ds-panel">

          <div className="ds-panel-heading">
            <div>
              <h2>Uploaded Dataset</h2>
              <p>{dataset.filename}</p>
            </div>

            <button
              className="ds-icon-button"
              disabled={Boolean(busy)}
              onClick={clearDataset}
              aria-label="Clear dataset"
            >
              <X size={20} />
            </button>
          </div>

          <div className="ds-success">
            <CheckCircle2 size={18} />
            Dataset uploaded and analyzed successfully
          </div>

          <div className="ds-preview">

            {type === "image" && (
              <img src={preview} alt="Wildlife dataset" />
            )}

            {type === "audio" && (
              <audio src={preview} controls />
            )}

            {type === "csv" && (
              <FileSpreadsheet size={60} />
            )}

          </div>

          <div className="ds-panel-heading">
            <h2>
              <ScanSearch size={20} />
              Quality Analysis
            </h2>
          </div>

          <div className="ds-metrics">
            {Object.entries(dataset.analysis)
              .filter(([key, value]) =>
                typeof value !== "object" &&
                key !== "status"
              )
              .map(([key, value]) => (
                <div className="ds-metric" key={key}>
                  <span>{key.replaceAll("_", " ")}</span>
                  <strong>{String(value)}</strong>
                </div>
              ))}
          </div>

          {dataset.analysis.warnings?.map(warning => (
            <div className="ds-warning" key={warning}>
              <AlertCircle size={16} />
              {warning}
            </div>
          ))}

          {type === "csv" &&
            dataset.analysis.preview?.length > 0 && (
              <div className="ds-table-wrap">
                <table className="ds-table">
                  <thead>
                    <tr>
                      {dataset.analysis.column_names.map(col => (
                        <th key={col}>{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {dataset.analysis.preview.map((row, i) => (
                      <tr key={i}>
                        {dataset.analysis.column_names.map(col => (
                          <td key={col}>
                            {String(row[col] ?? "Missing")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

        </section>
      )}

      <section className="ds-panel">
        <div className="ds-panel-heading">
          <div>
            <h2>Processing Toolkit</h2>
            <p>Transform your data into training-ready samples.</p>
          </div>
        </div>

        <div className="ds-tools">

          {tools.map(tool => {
            const Icon = tool.icon;

            return (
              <div className="ds-tool" key={tool.id}>
                <Icon size={26} />

                <h3>{tool.title}</h3>
                <p>{tool.description}</p>

                <button
                  className="ds-secondary"
                  disabled={!tool.enabled || Boolean(busy)}
                  onClick={() => processDataset(tool.id)}
                >
                  {busy === tool.id ? (
                    <>
                      <Loader2 size={16} className="ds-spin" />
                      Processing...
                    </>
                  ) : (
                    "Run Tool"
                  )}
                </button>

                {results[tool.id] && (
                  <div className="ds-result">
                    <CheckCircle2 size={18} />
                    {results[tool.id].status}

                    {results[tool.id].generated_count && (
                      <span>
                        {results[tool.id].generated_count}
                        {" samples generated"}
                      </span>
                    )}

                    <details>
                      <summary>View details</summary>
                      <pre>
                        {JSON.stringify(results[tool.id], null, 2)}
                      </pre>
                    </details>
                  </div>
                )}

              </div>
            );
          })}

        </div>
      </section>

      {spectrogram && (
        <section className="ds-panel">
          <div className="ds-panel-heading">
            <div>
              <h2>Acoustic Spectrogram</h2>
              <p>Time-frequency representation of wildlife audio</p>
            </div>
          </div>

          <img
            className="ds-spectrogram"
            src={spectrogram}
            alt="Generated wildlife acoustic spectrogram"
          />

          <a
            className="ds-secondary"
            href={spectrogram}
            target="_blank"
            rel="noreferrer"
          >
            Open Full Spectrogram
          </a>
        </section>
      )}

    </div>
  );
}
