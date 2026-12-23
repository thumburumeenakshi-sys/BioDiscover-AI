
import { useEffect, useMemo, useState } from "react";
import axios from "axios";

import {
  Brain,
  Activity,
  AlertTriangle,
  MapPin,
  Download,
  ShieldCheck,
  RefreshCw,
  Leaf,
  Search,
  Radar
} from "lucide-react";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend
} from "recharts";

import "./GhostPopulation.css";

const API = ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "/api/ghost");

const WAVES = ["W0", "W1", "W2", "W3"];

const percent = (value) =>
  value == null ? "—" : `${(value * 100).toFixed(1)}%`;

const label = (value) =>
  String(value || "").replaceAll("_", " ");

export default function GhostPopulation() {
  const [dashboard, setDashboard] = useState(null);
  const [occupancy, setOccupancy] = useState([]);
  const [trends, setTrends] = useState([]);
  const [audit, setAudit] = useState([]);

  const [species, setSpecies] = useState("all");
  const [region, setRegion] = useState("all");
  const [status, setStatus] = useState("all");
  const [search, setSearch] = useState("");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadData() {
    setLoading(true);
    setError("");

    try {
      const responses = await Promise.all([
        axios.get(`${API}/dashboard`),
        axios.get(`${API}/occupancy`),
        axios.get(`${API}/trends`),
        axios.get(`${API}/audit-plan`)
      ]);

      setDashboard(responses[0].data);
      setOccupancy(responses[1].data);
      setTrends(responses[2].data);
      setAudit(responses[3].data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Unable to connect to Ghost Population API."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadData();
  }, []);

  const speciesList = useMemo(
    () => [...new Set(occupancy.map(r => r.species_id))].sort(),
    [occupancy]
  );

  const regionList = useMemo(
    () => [...new Set(occupancy.map(r => r.region))].sort(),
    [occupancy]
  );

  const filteredOccupancy = useMemo(() => {
    return occupancy.filter(r =>
      (species === "all" || r.species_id === species) &&
      (region === "all" || r.region === region)
    );
  }, [occupancy, species, region]);

  const filteredTrends = useMemo(() => {
    return trends.filter(r =>
      (species === "all" || r.species_id === species) &&
      (region === "all" || r.region === region) &&
      (status === "all" || r.trend_status === status) &&
      `${r.site_id} ${r.species_id}`
        .toLowerCase()
        .includes(search.toLowerCase())
    );
  }, [trends, species, region, status, search]);

  const waveData = useMemo(() => {
    return WAVES.map(wave => {
      const rows = filteredOccupancy.filter(
        r => r.wave === wave
      );

      const mean = key => {
        const values = rows
          .map(r => r[key])
          .filter(v => typeof v === "number");

        return values.length
          ? Number(
              (values.reduce((a, b) => a + b, 0) /
                values.length * 100).toFixed(2)
            )
          : null;
      };

      return {
        wave,
        occupancy: mean("occupancy_probability"),
        detection: mean("raw_detection_rate"),
        uptime: mean("mean_uptime")
      };
    });
  }, [filteredOccupancy]);

  const heatmap = useMemo(() => {
    const groups = {};

    filteredOccupancy.forEach(r => {
      const key = `${r.site_id} / ${r.species_id}`;

      if (!groups[key]) groups[key] = {};

      groups[key][r.wave] = r.occupancy_probability;
    });

    return Object.entries(groups);
  }, [filteredOccupancy]);

  if (loading) {
    return (
      <div className="gp-page gp-loading">
        <Radar size={42} className="gp-spin" />
        <h2>Loading ecological intelligence...</h2>
      </div>
    );
  }

  if (error || !dashboard) {
    return (
      <div className="gp-page gp-panel">
        <AlertTriangle size={32} />
        <h2>Dashboard unavailable</h2>
        <p>{error}</p>
        <button className="gp-button" onClick={loadData}>
          Retry connection
        </button>
      </div>
    );
  }

  const { occupancy: model, ecology, audit: plan } = dashboard;

  const riskData = Object.entries(ecology.trend_counts)
    .map(([name, count]) => ({
      name: label(name),
      count
    }));

  const cards = [
    {
      name: "CAL validation accuracy",
      value: percent(model.metrics.accuracy),
      icon: Brain,
      detail: "5-fold site-grouped validation"
    },
    {
      name: "Occupancy predictions",
      value: model.blind_predictions.toLocaleString(),
      icon: Activity,
      detail: "Independent BLIND sites"
    },
    {
      name: "Probable local losses",
      value: ecology.trend_counts.probable_local_loss || 0,
      icon: AlertTriangle,
      detail: "Requires field confirmation"
    },
    {
      name: "Selected audit sites",
      value: plan.selected_sites,
      icon: MapPin,
      detail: `${plan.regions_covered} regions covered`
    }
  ];

  return (
    <div className="gp-page">

      {/* HERO */}

      <section className="gp-hero">
        <div>
          <span className="gp-eyebrow">
            <Leaf size={15} /> ECOLOGICAL INTELLIGENCE
          </span>

          <h1>The Ghost Population</h1>

          <p>
            Reveal hidden biodiversity patterns through
            sampling-bias correction, probabilistic
            occupancy modelling and scientific field
            verification.
          </p>

          <span className="gp-online">
            <span /> Model v{model.model_version} ready
          </span>
        </div>

        <div className="gp-hero-icon">
          <Radar size={100} strokeWidth={1} />
        </div>
      </section>

      {/* METRICS */}

      <div className="gp-metrics">
        {cards.map(({ name, value, icon: Icon, detail }) => (
          <div className="gp-panel gp-metric" key={name}>
            <Icon size={23} />
            <span>{name}</span>
            <strong>{value}</strong>
            <small>{detail}</small>
          </div>
        ))}
      </div>

      {/* MODEL PERFORMANCE */}

      <section className="gp-panel">
        <h2>Model performance</h2>
        <p className="gp-muted">
          CAL cross-validation · Not BLIND accuracy
        </p>

        <div className="gp-performance">
          {[
            ["Precision", percent(model.metrics.precision)],
            ["Recall", percent(model.metrics.recall)],
            ["F1 score", percent(model.metrics.f1_score)],
            ["ROC-AUC", model.metrics.roc_auc.toFixed(4)],
            ["Brier score", model.metrics.brier_score.toFixed(4)],
            [
              "Brier improvement",
              percent(
                1 - model.metrics.brier_score /
                model.metrics.prior_only_brier_score
              )
            ]
          ].map(([name, value]) => (
            <div key={name}>
              <span>{name}</span>
              <strong>{value}</strong>
            </div>
          ))}
        </div>
      </section>

      {/* FILTERS */}

      <section className="gp-panel gp-filters">
        <div>
          <label>Species</label>
          <select
            value={species}
            onChange={e => setSpecies(e.target.value)}
          >
            <option value="all">All species</option>
            {speciesList.map(s => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>

        <div>
          <label>Region</label>
          <select
            value={region}
            onChange={e => setRegion(e.target.value)}
          >
            <option value="all">All regions</option>
            {regionList.map(r => (
              <option key={r} value={r}>{r}</option>
            ))}
          </select>
        </div>

        <button className="gp-button" onClick={loadData}>
          <RefreshCw size={16} /> Refresh data
        </button>
      </section>

      {/* CHARTS */}

      <div className="gp-chart-grid">

        <section className="gp-panel">
          <h2>Corrected occupancy trends</h2>
          <p className="gp-muted">
            Filtered species and regions across survey waves
          </p>

          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={waveData}>
              <CartesianGrid
                stroke="#263449"
                strokeDasharray="4 4"
              />
              <XAxis dataKey="wave" stroke="#94a3b8" />
              <YAxis
                domain={[0, 100]}
                unit="%"
                stroke="#94a3b8"
              />
              <Tooltip
                contentStyle={{
                  background: "#101c2d",
                  border: "1px solid #334155",
                  borderRadius: 10,
                  color: "#fff"
                }}
              />
              <Legend />
              <Line
                type="linear"
                dataKey="occupancy"
                name="Corrected occupancy"
                stroke="#2dd4bf"
                strokeWidth={3}
              />
              <Line
                type="linear"
                dataKey="detection"
                name="Raw detection"
                stroke="#f59e0b"
                strokeWidth={2}
                strokeDasharray="6 4"
              />
              <Line
                type="linear"
                dataKey="uptime"
                name="Sensor uptime"
                stroke="#818cf8"
                strokeWidth={2}
              />
            </LineChart>
          </ResponsiveContainer>
        </section>

        <section className="gp-panel">
          <h2>Ecological risk distribution</h2>
          <p className="gp-muted">
            All BLIND site-species combinations
          </p>

          <ResponsiveContainer width="100%" height={300}>
            <BarChart
              data={riskData}
              layout="vertical"
              margin={{ left: 15 }}
            >
              <XAxis type="number" stroke="#94a3b8" />
              <YAxis
                type="category"
                dataKey="name"
                width={130}
                tick={{ fontSize: 11, fill: "#94a3b8" }}
              />
              <Tooltip
                contentStyle={{
                  background: "#101c2d",
                  border: "1px solid #334155",
                  color: "#fff"
                }}
              />
              <Bar
                dataKey="count"
                fill="#14b8a6"
                radius={[0, 6, 6, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </section>
      </div>

      {/* HEATMAP */}

      <section className="gp-panel">
        <h2>Species occupancy heatmap</h2>
        <p className="gp-muted">
          Estimated probability of presence at each site
          across four survey waves.
        </p>

        <div className="gp-heat-legend">
          <span>Low probability</span>
          <div />
          <span>High probability</span>
        </div>

        <div className="gp-table-wrap gp-heat-scroll">
          <table className="gp-table gp-heatmap">
            <thead>
              <tr>
                <th>Site / Species</th>
                {WAVES.map(w => <th key={w}>{w}</th>)}
              </tr>
            </thead>
            <tbody>
              {heatmap.map(([key, values]) => (
                <tr key={key}>
                  <td>{key}</td>
                  {WAVES.map(w => {
                    const p = values[w];

                    return (
                      <td key={w}>
                        <div
                          className="gp-heat-cell"
                          style={{
                            background:
                              p == null
                                ? "#334155"
                                : `hsl(${p * 160}, 65%, 28%)`
                          }}
                        >
                          {percent(p)}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="gp-muted">
          {heatmap.length} site-species combinations
        </p>
      </section>

      {/* INVESTIGATION QUEUE */}

      <section className="gp-panel">
        <div className="gp-section-heading">
          <div>
            <h2>Scientific investigation queue</h2>
            <p className="gp-muted">
              Prioritized ecological changes
            </p>
          </div>

          <a
            className="gp-button"
            href={`${API}/download/trends`}
          >
            <Download size={16} /> Export CSV
          </a>
        </div>

        <div className="gp-filters">
          <div className="gp-search">
            <Search size={17} />
            <input
              placeholder="Search site or species..."
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
          </div>

          <select
            value={status}
            onChange={e => setStatus(e.target.value)}
          >
            <option value="all">All ecological statuses</option>
            {Object.keys(ecology.trend_counts).map(s => (
              <option key={s} value={s}>{label(s)}</option>
            ))}
          </select>
        </div>

        <div className="gp-table-wrap gp-queue-scroll">
          <table className="gp-table">
            <thead>
              <tr>
                <th>Site</th>
                <th>Species</th>
                <th>W0</th>
                <th>W3</th>
                <th>Status</th>
                <th>Priority</th>
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody>
              {filteredTrends.map(r => (
                <tr key={`${r.site_id}-${r.species_id}`}>
                  <td>{r.site_id}</td>
                  <td>{r.species_id}</td>
                  <td>{percent(r.initial_occupancy)}</td>
                  <td>{percent(r.latest_occupancy)}</td>
                  <td>
                    <span className={`gp-status ${r.trend_status}`}>
                      {label(r.trend_status)}
                    </span>
                  </td>
                  <td>{percent(r.investigation_priority)}</td>
                  <td className="gp-explanation">
                    {r.explanation}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="gp-muted">
          {filteredTrends.length} matching investigations
        </p>
      </section>

      {/* FIELD VERIFICATION */}

      <section className="gp-panel">
        <div className="gp-section-heading">
          <div>
            <h2>Field verification optimizer</h2>
            <p className="gp-muted">{plan.algorithm}</p>
          </div>

          <a
            className="gp-button"
            href={`${API}/download/audit`}
          >
            <Download size={16} /> Download plan
          </a>
        </div>

        <div className="gp-budget">
          <span>Resource allocation</span>
          <strong>
            {plan.budget_used} / {plan.available_budget} units
          </strong>

          <div className="gp-progress">
            <div
              style={{
                width: `${plan.budget_utilization_percent}%`
              }}
            />
          </div>

          <p>{plan.remaining_budget} resource units remaining</p>
        </div>

        <div className="gp-region-grid">
          {Object.entries(plan.regional_coverage).map(
            ([name, count]) => (
              <div className="gp-region" key={name}>
                <MapPin size={20} />
                <span>{name}</span>
                <strong>{count} sites</strong>
                <small>
                  {count >= plan.minimum_sites_per_region
                    ? "Coverage satisfied"
                    : "Coverage insufficient"}
                </small>
              </div>
            )
          )}
        </div>

        <div className="gp-constraints">
          <ShieldCheck size={20} />
          Budget: {plan.budget_constraint_satisfied ? "Passed" : "Failed"}
          {" · "}
          Regional coverage: {
            plan.regional_constraint_satisfied ? "Passed" : "Failed"
          }
        </div>

        <div className="gp-table-wrap">
          <table className="gp-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Site</th>
                <th>Region</th>
                <th>Cost</th>
                <th>Loss cases</th>
                <th>Scientific value</th>
                <th>Selection reason</th>
              </tr>
            </thead>
            <tbody>
              {audit.map(r => (
                <tr key={r.site_id}>
                  <td>{r.visit_priority_rank}</td>
                  <td>{r.site_id}</td>
                  <td>{r.region}</td>
                  <td>{r.audit_cost}</td>
                  <td>{r.probable_losses}</td>
                  <td>{r.scientific_value.toFixed(3)}</td>
                  <td>{r.selection_reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* EXPORTS */}

      <section className="gp-panel">
        <h2>Scientific reports</h2>
        <div className="gp-export-grid">
          {[
            ["occupancy", "Occupancy predictions"],
            ["trends", "Ecological trends"],
            ["audit", "Field verification plan"],
            ["audit-cases", "Field investigation cases"]
          ].map(([key, name]) => (
            <a
              key={key}
              className="gp-button"
              href={`${API}/download/${key}`}
            >
              <Download size={17} /> {name}
            </a>
          ))}
        </div>
      </section>

      <div className="gp-disclaimer">
        <AlertTriangle size={20} />
        <p>
          AI predictions support scientific investigation.
          Probable species losses are not confirmed
          extinctions. Uncertainty and survey reliability
          must be considered before ecological conclusions.
        </p>
      </div>
    </div>
  );
}
