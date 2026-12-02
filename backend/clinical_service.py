
import numpy as np
import pandas as pd

from backend import database
from backend.clinical_inference import ClinicalSepsisPredictor


class ClinicalMonitoringService:

    def __init__(self):
        database.initialize_database()
        self.predictor = ClinicalSepsisPredictor()

        self.valid_features = set(
            self.predictor.base_features
        )

    def _build_hourly_observations(self, patient, records):

        if not patient["icu_admission_at"]:
            raise ValueError(
                "ICU admission timestamp is required."
            )

        admission_time = pd.to_datetime(
            patient["icu_admission_at"],
            utc=True,
            errors="coerce"
        )

        if pd.isna(admission_time):
            raise ValueError(
                "Invalid ICU admission timestamp."
            )

        rows = []

        for record in records:

            feature = record["feature_name"]

            if feature not in self.valid_features:
                continue

            timestamp = pd.to_datetime(
                record["recorded_at"],
                utc=True,
                errors="coerce"
            )

            if pd.isna(timestamp):
                continue

            elapsed_hours = (
                timestamp - admission_time
            ).total_seconds() / 3600

            if elapsed_hours < 0:
                raise ValueError(
                    "A measurement was recorded before ICU admission."
                )

            hour_number = int(np.floor(elapsed_hours)) + 1

            rows.append({
                "hour": hour_number,
                "feature": feature,
                "value": record["value"],
                "recorded_at": timestamp
            })

        if not rows:
            raise ValueError(
                "No valid clinical measurements found."
            )

        frame = pd.DataFrame(rows)

        # Sort measurements so the latest reading in each
        # hourly interval is selected.
        frame = frame.sort_values("recorded_at")

        hourly = frame.pivot_table(
            index="hour",
            columns="feature",
            values="value",
            aggfunc="last"
        )

        # Reconstruct every ICU hour, including hours
        # without recorded measurements.
        maximum_hour = int(hourly.index.max())

        hourly = hourly.reindex(
            range(1, maximum_hour + 1)
        )

        # Add patient demographics and ICU context.
        hourly["Age"] = patient["age"]
        hourly["Unit1"] = patient["unit1"]
        hourly["Unit2"] = patient["unit2"]
        hourly["HospAdmTime"] = patient["hosp_adm_time"]
        hourly["ICULOS"] = hourly.index.astype(float)

        gender = patient["gender"]

        if gender is not None:
            gender = str(gender).strip().lower()

            if gender in ("male", "m", "1"):
                hourly["Gender"] = 1
            elif gender in ("female", "f", "0"):
                hourly["Gender"] = 0

        # Enforce the exact feature order used during training.
        hourly = hourly.reindex(
            columns=self.predictor.base_features
        )

        return hourly.reset_index(drop=True)

    def predict_patient(self, patient_id):

        patient = database.get_patient(patient_id)

        if patient is None:
            raise ValueError("Patient not found.")

        records = database.get_clinical_measurements(
            patient_id
        )

        if not records:
            raise ValueError(
                "No clinical measurements found."
            )

        hourly_observations = self._build_hourly_observations(
            patient,
            records
        )

        result = self.predictor.predict(
            hourly_observations.to_dict(orient="records")
        )

        prediction_id = database.add_clinical_prediction(
            patient_id=patient_id,
            model_score=result["model_score"],
            threshold=result["threshold"],
            status=result["status"],
            observations_used=result["observations_used"]
        )

        result["patient_id"] = patient_id
        result["prediction_id"] = prediction_id

        return result

    def get_prediction_history(self, patient_id):

        patient = database.get_patient(patient_id)

        if patient is None:
            raise ValueError("Patient not found.")

        return database.get_clinical_predictions(
            patient_id
        )
