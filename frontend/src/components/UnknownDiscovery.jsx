
import { useEffect, useState } from "react";
import axios from "axios";

import {
  ScanSearch,
  Image,
  AudioLines,
  Microscope,
  AlertTriangle,
  RefreshCw,
  Layers,
  Activity
} from "lucide-react";

import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend
} from "recharts";

import "./GhostPopulation.css";

const API =
  ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "/api/discovery/clusters");

const COLORS = [
  "#2dd4bf",
  "#818cf8",
  "#f59e0b",
  "#ec4899",
  "#60a5fa"
];

export default function UnknownDiscovery() {
  const [modality, setModality] = useState("image");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [filter, setFilter] = useState("all");

  useEffect(() => {
    const controller = new AbortController();

    setLoading(true);
    setError("");
    setData(null);
    setFilter("all");

    axios.get(`${API}/${modality}`, {
      signal: controller.signal
    })
      .then(response => {
        setData(response.data);
        setLoading(false);
      })
      .catch(err => {
        if (controller.signal.aborted) return;

        setError(
          err.response?.data?.detail ||
          "Unable to load discovery results."
        );

        setLoading(false);
      });

    return () => controller.abort();
  }, [modality, refresh]);

  const observations = data?.observations || [];

  const filtered = observations.filter(row =>
    filter === "all" ||
    String(row.cluster_id) === filter
  );

  const groups = [
    ...new Set(observations.map(r => r.cluster_id))
  ].sort((a, b) => a - b);

  const coverage = data?.total_observations
    ? (
        (data.total_observations -
          data.unclustered_observations) /
        data.total_observations * 100
      ).toFixed(1)
    : "0";

  return (
    <div className="gp-page">

      <section className="gp-hero">
        <div>
          <span className="gp-eyebrow">
            <ScanSearch size={16} />
            OPEN-SET BIODIVERSITY DISCOVERY
          </span>

          <h1>Unknown Species Discovery</h1>

          <p>
            Discover recurring unfamiliar biological
            patterns through unsupervised clustering
            and scientific investigation.
          </p>
        </div>

        <div className="gp-hero-icon">
          <Microscope size={90} strokeWidth={1} />
        </div>
      </section>

      <section className="gp-panel gp-filters">

        <button
          className="gp-button"
          aria-pressed={modality === "image"}
          onClick={() => setModality("image")}
          style={{
            opacity: modality === "image" ? 1 : 0.6
          }}
        >
          <Image size={18} /> Image Discovery
        </button>

        <button
          className="gp-button"
          aria-pressed={modality === "audio"}
          onClick={() => setModality("audio")}
          style={{
            opacity: modality === "audio" ? 1 : 0.6
          }}
        >
          <AudioLines size={18} /> Acoustic Discovery
        </button>

        <button
          className="gp-button"
          disabled={loading}
          onClick={() => setRefresh(v => v + 1)}
        >
          <RefreshCw size={16} /> Re-run clustering
        </button>

      </section>

      {loading && (
        <section className="gp-panel gp-loading">
          <ScanSearch size={40} className="gp-spin" />
          <h2>Analyzing biological patterns...</h2>
          <p>Extracting features and clustering observations.</p>
        </section>
      )}

      {error && (
        <section className="gp-panel">
          <AlertTriangle size={28} />
          <h2>Discovery unavailable</h2>
          <p>{error}</p>
        </section>
      )}

      {data && !loading && (
        <>

          <div className="gp-metrics">
            {[
              ["Observations", data.total_observations],
              ["Pattern clusters", data.total_clusters],
              ["Unclustered", data.unclustered_observations],
              ["Clustering coverage", `${coverage}%`]
            ].map(([name, value]) => (
              <div
                className="gp-panel gp-metric"
                key={name}
              >
                <Activity size={22} />
                <span>{name}</span>
                <strong>{value}</strong>
                <small>Held-out unknown dataset</small>
              </div>
            ))}
          </div>

          <section className="gp-panel">
            <h2>Biological pattern visualization</h2>

            <p className="gp-muted">
              {data.algorithm} · {modality} features
            </p>

            <ResponsiveContainer
              width="100%"
              height={380}
            >
              <ScatterChart
                margin={{
                  top: 15,
                  right: 25,
                  bottom: 20,
                  left: 5
                }}
              >
                <CartesianGrid
                  stroke="#263449"
                  strokeDasharray="4 4"
                />

                <XAxis
                  type="number"
                  dataKey="x"
                  name="PC1"
                  stroke="#94a3b8"
                  label={{
                    value: "Principal component 1",
                    position: "bottom",
                    fill: "#94a3b8"
                  }}
                />

                <YAxis
                  type="number"
                  dataKey="y"
                  name="PC2"
                  stroke="#94a3b8"
                />

                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length)
                      return null;

                    const row = payload[0].payload;

                    return (
                      <div className="gp-panel">
                        <strong>{row.filename}</strong>
                        <p>
                          Cluster: {
                            row.cluster_id === -1
                              ? "Unclustered"
                              : row.cluster_id
                          }
                        </p>
                        <p>
                          PC1: {row.x} · PC2: {row.y}
                        </p>
                      </div>
                    );
                  }}
                />

                <Legend verticalAlign="top" />

                {groups.map(id => (
                  <Scatter
                    key={id}
                    name={
                      id === -1
                        ? "Unclustered"
                        : `Cluster ${id}`
                    }
                    data={observations.filter(
                      r => r.cluster_id === id
                    )}
                    fill={
                      id === -1
                        ? "#94a3b8"
                        : COLORS[id % COLORS.length]
                    }
                  />
                ))}

              </ScatterChart>
            </ResponsiveContainer>
          </section>

          <section className="gp-panel">
            <h2>Clustering quality</h2>

            <div className="gp-performance">
              <div>
                <span>Algorithm</span>
                <strong>{data.algorithm}</strong>
              </div>

              <div>
                <span>Silhouette score</span>
                <strong>
                  {data.silhouette_score == null
                    ? "N/A"
                    : data.silhouette_score.toFixed(4)}
                </strong>
              </div>

              <div>
                <span>Scientific review</span>
                <strong>Required</strong>
              </div>
            </div>

            <p
              className="gp-muted"
              style={{ marginTop: 16 }}
            >
              {data.silhouette_score == null
                ? "Silhouette score is unavailable because fewer than two valid clusters were identified."
                : "Higher silhouette scores indicate better cluster separation. Clusters are not confirmed species identities."}
            </p>
          </section>

          <section className="gp-panel">
            <h2>Discovered pattern clusters</h2>

            <div className="gp-performance">
              {data.clusters.map(cluster => (
                <div key={cluster.cluster_id}>
                  <Layers size={22} color="#2dd4bf" />
                  <span>
                    Cluster {cluster.cluster_id}
                  </span>
                  <strong>
                    {cluster.sample_count} samples
                  </strong>
                  <small>Investigation required</small>
                </div>
              ))}

              <div>
                <AlertTriangle
                  size={22}
                  color="#f59e0b"
                />
                <span>Unclustered observations</span>
                <strong>
                  {data.unclustered_observations}
                </strong>
                <small>Individual review required</small>
              </div>
            </div>
          </section>

          <section className="gp-panel">
            <div className="gp-section-heading">
              <div>
                <h2>Scientific investigation queue</h2>
                <p className="gp-muted">
                  Review unfamiliar biological observations
                </p>
              </div>

              <div>
                <select
                  value={filter}
                  onChange={e => setFilter(e.target.value)}
                >
                  <option value="all">
                    All observations
                  </option>

                  {groups.map(id => (
                    <option key={id} value={id}>
                      {id === -1
                        ? "Unclustered"
                        : `Cluster ${id}`}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="gp-table-wrap gp-queue-scroll">
              <table className="gp-table">
                <thead>
                  <tr>
                    <th>Observation</th>
                    <th>Filename</th>
                    <th>Cluster</th>
                    <th>PC1</th>
                    <th>PC2</th>
                    <th>Status</th>
                  </tr>
                </thead>

                <tbody>
                  {filtered.map(row => (
                    <tr key={row.observation_id}>
                      <td>{row.observation_id}</td>
                      <td>{row.filename}</td>
                      <td>
                        {row.cluster_id === -1
                          ? "Unclustered"
                          : `Cluster ${row.cluster_id}`}
                      </td>
                      <td>{row.x.toFixed(3)}</td>
                      <td>{row.y.toFixed(3)}</td>
                      <td>
                        <span className="gp-status">
                          {row.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="gp-muted">
              {filtered.length} matching observations
            </p>
          </section>

          <div className="gp-disclaimer">
            <AlertTriangle size={22} />

            <p>
              Discovered clusters represent similar
              feature patterns, not confirmed new species.
              Environmental artifacts and recording
              conditions may influence clustering.
              Expert verification is required.
            </p>
          </div>

        </>
      )}
    </div>
  );
}
