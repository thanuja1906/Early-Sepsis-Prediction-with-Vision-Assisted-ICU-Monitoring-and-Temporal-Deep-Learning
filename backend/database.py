
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "backend" / "patient_monitoring.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                age REAL,
                gender TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS clinical_measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                measurement_type TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                value REAL,
                unit TEXT,
                FOREIGN KEY (patient_id)
                    REFERENCES patients(patient_id)
            );

            CREATE TABLE IF NOT EXISTS vision_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                region TEXT,
                estimated_heart_rate REAL,
                signal_quality_note TEXT,
                FOREIGN KEY (patient_id)
                    REFERENCES patients(patient_id)
            );

            CREATE TABLE IF NOT EXISTS clinical_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                model_score REAL NOT NULL,
                threshold REAL NOT NULL,
                status TEXT NOT NULL,
                observations_used INTEGER NOT NULL,
                FOREIGN KEY (patient_id)
                    REFERENCES patients(patient_id)
            );
        """)

    migrate_patient_schema()

def migrate_patient_schema():
    with get_connection() as connection:
        existing_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(patients)"
            ).fetchall()
        }

        new_columns = {
            "unit1": "REAL",
            "unit2": "REAL",
            "hosp_adm_time": "REAL",
            "icu_admission_at": "TEXT",
            "location": "TEXT"
        }

        for column, data_type in new_columns.items():
            if column not in existing_columns:
                connection.execute(
                    f"ALTER TABLE patients ADD COLUMN {column} {data_type}"
                )



def create_patient(
    patient_id,
    name,
    age=None,
    gender=None,
    location=None,
    unit1=None,
    unit2=None,
    hosp_adm_time=None,
    icu_admission_at=None
):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO patients
            (
                patient_id,
                name,
                age,
                gender,
                location,
                created_at,
                unit1,
                unit2,
                hosp_adm_time,
                icu_admission_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                name,
                age,
                gender,
                location,
                datetime.now(timezone.utc).isoformat(),
                unit1,
                unit2,
                hosp_adm_time,
                icu_admission_at
            )
        )
def get_patient(patient_id):
    with get_connection() as connection:
        return connection.execute(
            "SELECT * FROM patients WHERE patient_id = ?",
            (patient_id,)
        ).fetchone()


def list_patients():
    with get_connection() as connection:
        return connection.execute(
            "SELECT * FROM patients ORDER BY created_at DESC"
        ).fetchall()


def add_clinical_measurement(
    patient_id,
    feature_name,
    value,
    measurement_type="vital",
    unit=None,
    recorded_at=None
):
    if measurement_type not in ("vital", "lab"):
        raise ValueError("measurement_type must be 'vital' or 'lab'")

    timestamp = recorded_at or datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO clinical_measurements
            (patient_id, recorded_at, measurement_type,
             feature_name, value, unit)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                timestamp,
                measurement_type,
                feature_name,
                value,
                unit
            )
        )


def get_clinical_measurements(patient_id):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT * FROM clinical_measurements
            WHERE patient_id = ?
            ORDER BY recorded_at ASC
            """,
            (patient_id,)
        ).fetchall()


def add_vision_observation(
    patient_id,
    estimated_heart_rate,
    region=None,
    signal_quality_note=None,
    recorded_at=None
):
    timestamp = recorded_at or datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO vision_observations
            (patient_id, recorded_at, region,
             estimated_heart_rate, signal_quality_note)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                timestamp,
                region,
                estimated_heart_rate,
                signal_quality_note
            )
        )


def get_vision_observations(patient_id):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT * FROM vision_observations
            WHERE patient_id = ?
            ORDER BY recorded_at ASC
            """,
            (patient_id,)
        ).fetchall()

def add_clinical_prediction(
    patient_id,
    model_score,
    threshold,
    status,
    observations_used
):
    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO clinical_predictions
            (patient_id, recorded_at, model_score,
             threshold, status, observations_used)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                timestamp,
                model_score,
                threshold,
                status,
                observations_used
            )
        )

        return cursor.lastrowid


def get_clinical_predictions(patient_id):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT * FROM clinical_predictions
            WHERE patient_id = ?
            ORDER BY recorded_at DESC
            """,
            (patient_id,)
        ).fetchall()
if __name__ == "__main__":
    initialize_database()
    print("Patient monitoring database initialized.")
    print("Database:", DATABASE_PATH)
