import { useEffect, useState } from "react";
import {
  Dna, LayoutDashboard, Database, FlaskConical,
  Brain, BarChart3, Network, RefreshCw,
  Activity, ArrowUpRight, Plus, Bell,
  Settings, Menu, X, ChevronRight
} from "lucide-react";
import { motion } from "framer-motion";
import axios from "axios";
import "./App.css";
import DatasetStudio from "./components/DatasetStudio";
import SyntheticLab from "./components/SyntheticLab";
import ModelTraining from "./components/ModelTraining";
import GhostPopulation from "./components/GhostPopulation";
import { Radar } from "lucide-react";
import UnknownDiscovery from "./components/UnknownDiscovery";
import { ScanSearch } from "lucide-react";
import MultimodalFusion from "./components/MultimodalFusion";
import ModelEvaluation from "./components/ModelEvaluation";
import CustomModels from "./components/CustomModels";
import AdaptiveEngine from "./components/AdaptiveEngine";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Dataset Studio", icon: Database },
  { name: "Synthetic Lab", icon: FlaskConical },
  { name: "Model Training", icon: Brain },
  { name: "Unknown Discovery", icon: ScanSearch },
  { name: "Model Evaluation", icon: BarChart3 },
  { name: "Custom Models", icon: Network },
  { name: "Adaptive Engine", icon: RefreshCw },
  { name: "Ghost Population", icon: Radar },
  { name: "Multimodal Fusion", icon: Network },
];

function DNAAnimation() {
  return (
    <div className="dna-animation">
      {Array.from({ length: 24 }, (_, i) => (
        <div
          className="dna-strand"
          key={i}
          style={{
            top: `${i * 9}px`,
            animationDelay: `${i * -0.12}s`,
          }}
        >
          <span />
          <div className="dna-bond" />
          <span />
        </div>
      ))}
    </div>
  );
}

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [backendOnline, setBackendOnline] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [live, setLive] = useState({});

  useEffect(() => {
    if (activePage !== "Overview") return;
    let cancelled = false;
    const endpoints = {
      custom: "/custom-models/summary",
      adaptive: "/adaptive/summary",
      registry: "/adaptive/model-registry",
      history: "/adaptive/training-history",
      image: "/discovery/clusters/image",
      audio: "/discovery/clusters/audio",
      ghost: "/ghost/dashboard"
    };
    async function refresh() {
      const entries = await Promise.all(Object.entries(endpoints).map(async ([key, path]) => {
        try {
          const { data } = await axios.get(`${(import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "")}/api${path}`, { timeout: 120000 });
          return [key, data];
        } catch { return [key, null]; }
      }));
      if (!cancelled) setLive(Object.fromEntries(entries));
    }
    refresh();
    return () => { cancelled = true; };
  }, [activePage]);

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const response = await axios.get(
          ((import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "") + "/api/health"),
          { timeout: 3000 }
        );
        setBackendOnline(response.data.status === "healthy");
      } catch {
        setBackendOnline(false);
      }
    };

    checkHealth();
    const timer = setInterval(checkHealth, 10000);
    return () => clearInterval(timer);
  }, []);

  const navigate = (page) => {
    setActivePage(page);
    setSidebarOpen(false);
  };

  const pct = v => Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "—";
  const modalities = live.custom?.modalities;
  const modelRows = ["image", "audio"].map(name => ({
    name,
    baseline: modalities?.[name]?.baseline?.accuracy,
    candidate: modalities?.[name]?.candidate?.accuracy,
    samples: modalities?.[name]?.candidate?.training_samples
  }));
  const stats = [
    { title: "Registered Models", value: live.registry?.models?.length ?? "—", icon: Brain, color: "blue", note: "All registered versions" },
    { title: "Verified Observations", value: live.adaptive?.verified_observations ?? "—", icon: Database, color: "teal", note: "Human-reviewed feedback" },
    { title: "Image V2 Validation", value: pct(modelRows[0].candidate), icon: Activity, color: "purple", note: "Experimental candidate" },
    { title: "Audio V2 Validation", value: pct(modelRows[1].candidate), icon: Activity, color: "orange", note: "Includes environmental noise" },
    { title: "Image Unknown Clusters", value: live.image?.total_clusters ?? live.image?.cluster_count ?? live.image?.clusters?.length ?? "—", icon: ScanSearch, color: "teal", note: "Held-out pilot observations" },
    { title: "Audio Unknown Clusters", value: live.audio?.total_clusters ?? live.audio?.cluster_count ?? live.audio?.clusters?.length ?? "—", icon: ScanSearch, color: "blue", note: "Not confirmed new species" },
    { title: "Completed Adaptive Runs", value: live.history?.runs?.filter(r => r.status === "completed").length ?? "—", icon: RefreshCw, color: "purple", note: "Recent training history" },
    { title: "Training Eligible Feedback", value: live.adaptive?.training_eligible_samples ?? "—", icon: Database, color: "orange", note: "Verified eligible samples" }
  ];

  return (
    <div className="app-layout">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Dna size={30} /></div>
          <div>
            <h2>BioDiscover<span> AI</span></h2>
            <small>RESEARCH PLATFORM</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${activePage === name ? "active" : ""}`}
              onClick={() => navigate(name)}
            >
              <Icon size={19} />
              <span>{name}</span>
              {activePage === name && <ChevronRight size={15} />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <button
            className="nav-item"
            onClick={() => navigate("Settings")}
          >
            <Settings size={19} /> Settings
          </button>

          <div className="system-status">
            <div className="status-line">
              <span className={`status-dot ${backendOnline ? "online" : "offline"}`} />
              {backendOnline ? "Backend Online" : "Backend Offline"}
            </div>
            <small>Local research workspace</small>
            <small>BioDiscover AI v1.0</small>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="menu-button"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle navigation"
            >
              {sidebarOpen ? <X /> : <Menu />}
            </button>
            Workspace <ChevronRight size={15} /> {activePage}
          </div>

          <div className="topbar-right">
            <span className="research-badge">Research Mode</span>
            <div title="Notifications not yet available">
              <Bell size={20} />
            </div>
            <div className="avatar">M</div>
          </div>
        </header>

        {activePage === "Overview" ? (
          <motion.div
            className="dashboard"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
          >
            <section className="hero">
              <div className="hero-content">
                <div className="eyebrow">
                  INTELLIGENT BIODIVERSITY DISCOVERY
                </div>

                <h1>Discover. Train.<br /><span>Evolve.</span></h1>

                <p>
                  Accelerate biodiversity research with adaptive
                  intelligence and end-to-end AI experimentation.
                </p>

                <button
                  className="primary-button"
                  onClick={() => navigate("Dataset Studio")}
                >
                  <Plus size={18} /> New Experiment
                </button>
              </div>

              <DNAAnimation />
            </section>

            <div className="section-heading">
              <h2>Research Overview</h2>
              <span>Workspace statistics</span>
            </div>

            <section className="stats-grid">
              {stats.map(({ title, value, icon: Icon, color, note }, i) => (
                <motion.div
                  className="stat-card"
                  key={title}
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.1 }}
                  whileHover={{ y: -5 }}
                >
                  <div className="stat-top">
                    <div className={`stat-icon ${color}`}>
                      <Icon size={21} />
                    </div>
                    <ArrowUpRight size={17} />
                  </div>
                  <p>{title}</p>
                  <h2>{value}</h2>
                  <small>{note}</small>
                </motion.div>
              ))}
            </section>

            <section className="analytics-grid">
              <div className="panel">
                <h3>Model Performance</h3>
                <p>Training and validation metrics</p>
                <div style={{ display: "grid", gap: 18, padding: "20px 0" }}>
                  {modelRows.map(row => (
                    <div key={row.name}>
                      <h4 style={{ textTransform: "capitalize" }}>{row.name}</h4>
                      {[["V1", row.baseline, "#64748b"], ["V2 candidate", row.candidate, "#2dd4bf"]].map(([label, value, color]) => (
                        <div key={label} style={{ marginTop: 10 }}>
                          <div style={{ display: "flex", justifyContent: "space-between" }}><small>{label}</small><strong>{pct(value)}</strong></div>
                          <div style={{ background: "#243244", height: 8, borderRadius: 8, marginTop: 5 }}><div style={{ width: `${Number.isFinite(value) ? Math.max(0, Math.min(100, value * 100)) : 0}%`, height: 8, background: color, borderRadius: 8 }} /></div>
                        </div>
                      ))}
                    </div>
                  ))}
                  <small>Validation accuracy is not independent test accuracy.</small>
                  <button className="secondary-button" onClick={() => navigate("Model Evaluation")}>View Independent Test Results</button>
                </div>
              </div>

              <div className="panel adaptive-panel">
                <h3>Adaptive Intelligence</h3>
                <p>Continuous model improvement</p>

                <div className="adaptive-ring">
                  <Brain size={40} />
                </div>

                <h4>{live.adaptive?.pending_reviews ?? "—"} pending reviews</h4>
                <p>{live.adaptive?.human_corrections ?? "—"} human corrections recorded</p>
                <p>Automatic model promotion is disabled.</p>

                <button
                  className="secondary-button"
                  onClick={() => navigate("Adaptive Engine")}
                >
                  Explore Engine
                </button>
              </div>
            </section>

            <section className="panel" style={{ marginBottom: 20 }}>
              <h3>Ghost Population Intelligence</h3>
              <p>{live.ghost ? "Ecological analysis reports available" : "Report unavailable or loading"}</p>
              <p>Sampling-bias correction, occupancy estimation and field verification planning.</p>
              <button className="secondary-button" onClick={() => navigate("Ghost Population")}>Explore Ecological Findings</button>
            </section>
            <section className="panel pipeline">
              <h3>Research Pipeline</h3>
              <p>From raw data to adaptive intelligence</p>

              <div className="pipeline-steps">
                {[
                  "Upload", "Optimize", "Generate",
                  "Train", "Evaluate", "Adapt"
                ].map((step, i) => (
                  <div className="pipeline-step" key={step}>
                    <div className="step-number">{i + 1}</div>
                    <span>{step}</span>
                  </div>
                ))}
              </div>
            </section>

            <footer>
              BioDiscover AI · Biodiversity Research Platform
            </footer>
          </motion.div>
     ) : activePage === "Dataset Studio" ? (
  <DatasetStudio />
) : activePage === "Synthetic Lab" ? (
  <SyntheticLab />
) : activePage === "Model Training" ? (
  <ModelTraining />
) : activePage === "Ghost Population" ? (
  <GhostPopulation />
) : activePage === "Unknown Discovery" ? (
  <UnknownDiscovery />
) : activePage === "Multimodal Fusion" ? (
  <MultimodalFusion />
) : activePage === "Model Evaluation" ? (
  <ModelEvaluation />
) : activePage === "Custom Models" ? (
  <CustomModels />
) : activePage === "Adaptive Engine" ? (
  <AdaptiveEngine />
) : (
  <motion.section
    key={activePage}
            className="module-page panel"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
          >
            <Dna size={48} />
            <h1>{activePage}</h1>
            <p>Research workspace. API connectivity is configured for the current environment.</p>
            <button
              className="primary-button"
              onClick={() => navigate("Overview")}
            >
              Back to Dashboard
            </button>
          </motion.section>
        )}
      </main>
    </div>
  );
}

export default App;