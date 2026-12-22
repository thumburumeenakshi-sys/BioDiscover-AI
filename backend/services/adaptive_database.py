
from pathlib import Path
from contextlib import contextmanager

import sqlite3


ROOT = Path(__file__).resolve().parents[2]

STORAGE = ROOT / "backend/storage/adaptive"

DATABASE = STORAGE / "adaptive.db"

OBSERVATIONS = STORAGE / "observations"

REPORTS = STORAGE / "reports"

MODELS = ROOT / "backend/storage/models/adaptive"


for directory in [
    STORAGE,
    OBSERVATIONS,
    REPORTS,
    MODELS
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


@contextmanager
def get_connection():

    connection = sqlite3.connect(
        DATABASE,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


def initialize_database():

    with get_connection() as connection:

        connection.execute(
            "PRAGMA journal_mode = WAL"
        )

        connection.executescript("""

        CREATE TABLE IF NOT EXISTS observations (

            observation_id TEXT PRIMARY KEY,

            filename TEXT NOT NULL,

            file_path TEXT NOT NULL,

            file_hash TEXT NOT NULL UNIQUE,

            modality TEXT NOT NULL
                CHECK(modality IN ('image', 'audio')),

            predicted_label TEXT,

            candidate_species TEXT,

            prediction_status TEXT,

            confidence REAL
                CHECK(confidence BETWEEN 0 AND 1),

            confidence_margin REAL,

            model_version TEXT NOT NULL,

            prediction_json TEXT NOT NULL,

            review_status TEXT NOT NULL
                DEFAULT 'pending'
                CHECK(
                    review_status IN (
                        'pending',
                        'verified',
                        'rejected'
                    )
                ),

            priority_score REAL NOT NULL
                DEFAULT 0,

            created_at TEXT NOT NULL

        );


        CREATE TABLE IF NOT EXISTS feedback (

            feedback_id TEXT PRIMARY KEY,

            observation_id TEXT NOT NULL,

            verified_label TEXT,

            reviewer TEXT NOT NULL,

            notes TEXT,

            decision TEXT NOT NULL
                CHECK(
                    decision IN (
                        'verified',
                        'rejected'
                    )
                ),

            training_eligible INTEGER NOT NULL
                DEFAULT 0
                CHECK(training_eligible IN (0, 1)),

            created_at TEXT NOT NULL,

            FOREIGN KEY(observation_id)
                REFERENCES observations(observation_id)

        );


        CREATE TABLE IF NOT EXISTS training_runs (

            run_id TEXT PRIMARY KEY,

            modality TEXT NOT NULL,

            base_version TEXT NOT NULL,

            candidate_version TEXT,

            feedback_samples INTEGER DEFAULT 0,

            training_samples INTEGER DEFAULT 0,

            status TEXT NOT NULL,

            baseline_metrics TEXT,

            candidate_metrics TEXT,

            report_json TEXT,

            started_at TEXT NOT NULL,

            completed_at TEXT

        );


        CREATE TABLE IF NOT EXISTS model_registry (

            registry_id TEXT PRIMARY KEY,

            model_version TEXT NOT NULL,

            modality TEXT NOT NULL,

            algorithm TEXT NOT NULL,

            model_path TEXT NOT NULL,

            metrics_json TEXT,

            deployment_status TEXT NOT NULL
                CHECK(
                    deployment_status IN (
                        'candidate',
                        'active',
                        'archived',
                        'blocked'
                    )
                ),

            created_at TEXT NOT NULL,

            UNIQUE(model_version, modality)

        );


        CREATE TABLE IF NOT EXISTS drift_reports (

            report_id TEXT PRIMARY KEY,

            modality TEXT NOT NULL,

            model_version TEXT NOT NULL,

            sample_count INTEGER NOT NULL,

            drift_score REAL,

            drift_status TEXT NOT NULL,

            report_json TEXT NOT NULL,

            created_at TEXT NOT NULL

        );


        CREATE INDEX IF NOT EXISTS idx_review_queue

        ON observations(
            review_status,
            priority_score DESC
        );


        CREATE INDEX IF NOT EXISTS idx_feedback_observation

        ON feedback(observation_id);


        CREATE INDEX IF NOT EXISTS idx_model_registry

        ON model_registry(
            modality,
            deployment_status
        );

        """)

    return {
        "success": True,
        "database": str(DATABASE),
        "message": "Adaptive AI database initialized"
    }


def get_database_summary():

    tables = [
        "observations",
        "feedback",
        "training_runs",
        "model_registry",
        "drift_reports"
    ]

    summary = {}

    with get_connection() as connection:

        for table in tables:

            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            summary[table] = count

    return summary
