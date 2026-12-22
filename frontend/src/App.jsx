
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

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const response = await axios.get(
          "http://127.0.0.1:8000/api/health",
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

  const stats = [
    { title: "Total Datasets", value: "0", icon: Database, color: "teal" },
    { title: "Trained Models", value: "0", icon: Brain, color: "blue" },
    { title: "Best Accuracy", value: "—", icon: Activity, color: "purple" },
    { title: "Adaptive Cycles", value: "0", icon: RefreshCw, color: "orange" },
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
              {stats.map(({ title, value, icon: Icon, color }, i) => (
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
                  <small>Awaiting experiment</small>
                </motion.div>
              ))}
            </section>

            <section className="analytics-grid">
              <div className="panel">
                <h3>Model Performance</h3>
                <p>Training and validation metrics</p>
                <div className="empty-chart">
                  <BarChart3 size={44} />
                  <h4>No training runs yet</h4>
                  <span>Train your first model to view analytics.</span>
                  <button
                    className="secondary-button"
                    onClick={() => navigate("Model Training")}
                  >
                    Train Model
                  </button>
                </div>
              </div>

              <div className="panel adaptive-panel">
                <h3>Adaptive Intelligence</h3>
                <p>Continuous model improvement</p>

                <div className="adaptive-ring">
                  <Brain size={40} />
                </div>

                <h4>Awaiting Initial Model</h4>
                <p>Adaptive learning has not started.</p>

                <button
                  className="secondary-button"
                  onClick={() => navigate("Adaptive Engine")}
                >
                  Explore Engine
                </button>
              </div>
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
) : (
  <motion.section
    key={activePage}
            className="module-page panel"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
          >
            <Dna size={48} />
            <h1>{activePage}</h1>
            <p>This module is under development.</p>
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