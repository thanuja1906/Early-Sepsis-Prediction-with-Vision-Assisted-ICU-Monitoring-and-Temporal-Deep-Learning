
from pathlib import Path

import pandas as pd

from backend import database


LAB_ALIASES = {
    "baseexcess": "BaseExcess",
    "hco3": "HCO3",
    "bicarbonate": "HCO3",
    "ph": "pH",
    "paco2": "PaCO2",
    "sao2": "SaO2",
    "ast": "AST",
    "bun": "BUN",
    "bloodureanitrogen": "BUN",
    "alkalinephosphatase": "Alkalinephos",
    "calcium": "Calcium",
    "chloride": "Chloride",
    "creatinine": "Creatinine",
    "directbilirubin": "Bilirubin_direct",
    "bilirubindirect": "Bilirubin_direct",
    "glucose": "Glucose",
    "lactate": "Lactate",
    "magnesium": "Magnesium",
    "phosphate": "Phosphate",
    "potassium": "Potassium",
    "totalbilirubin": "Bilirubin_total",
    "bilirubintotal": "Bilirubin_total",
    "troponini": "TroponinI",
    "hematocrit": "Hct",
    "hct": "Hct",
    "hemoglobin": "Hgb",
    "hgb": "Hgb",
    "ptt": "PTT",
    "wbc": "WBC",
    "whitebloodcellcount": "WBC",
    "fibrinogen": "Fibrinogen",
    "platelets": "Platelets"
}


def normalize_name(name):
    return "".join(
        character.lower()
        for character in str(name)
        if character.isalnum()
    )


def import_lab_report(
    patient_id,
    file_path,
    recorded_at=None
):

    patient = database.get_patient(patient_id)

    if patient is None:
        raise ValueError("Patient not found.")

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".csv":
        report = pd.read_csv(path)

    elif path.suffix.lower() in (".xlsx", ".xls"):
        report = pd.read_excel(path)

    else:
        raise ValueError(
            "Supported formats are CSV, XLSX and XLS."
        )

    report.columns = [
        normalize_name(column)
        for column in report.columns
    ]

    required_columns = {"testname", "value"}

    if not required_columns.issubset(report.columns):
        raise ValueError(
            "Report must contain test_name and value columns."
        )

    if "unit" not in report.columns:
        report["unit"] = None

    if "recordedat" not in report.columns:
        report["recordedat"] = recorded_at

    imported = []
    skipped = []

    for _, row in report.iterrows():

        original_name = row["testname"]
        normalized_name = normalize_name(original_name)

        feature_name = LAB_ALIASES.get(normalized_name)

        if feature_name is None:
            skipped.append(str(original_name))
            continue

        value = pd.to_numeric(
            row["value"],
            errors="coerce"
        )

        if pd.isna(value):
            skipped.append(str(original_name))
            continue

        timestamp = row["recordedat"]

        if pd.isna(timestamp) if not isinstance(timestamp, str) else not timestamp.strip():
            timestamp = recorded_at

        if timestamp is None:
            raise ValueError(
                f"Missing recording time for {original_name}. "
                "Supply recorded_at or include recorded_at in the report."
            )

        timestamp = pd.to_datetime(
            timestamp,
            utc=True,
            errors="coerce"
        )

        if pd.isna(timestamp):
            raise ValueError(
                f"Invalid recording time for {original_name}."
            )

        unit = row["unit"]

        if pd.isna(unit):
            unit = None

        database.add_clinical_measurement(
            patient_id=patient_id,
            feature_name=feature_name,
            value=float(value),
            measurement_type="lab",
            unit=unit,
            recorded_at=timestamp.isoformat()
        )

        imported.append(feature_name)

    return {
        "patient_id": patient_id,
        "imported_count": len(imported),
        "imported_features": imported,
        "skipped_count": len(skipped),
        "skipped_tests": skipped
    }
