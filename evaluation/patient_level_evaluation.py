
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
DATA_DIR = PROJECT_ROOT / "datasets" / "processed"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD TEST RESULTS
# ==========================================

y_true = np.load(RESULTS_DIR / "test_labels.npy")
y_pred = np.load(RESULTS_DIR / "test_predictions.npy")
probabilities = np.load(RESULTS_DIR / "test_probabilities.npy")

offsets = pd.read_csv(DATA_DIR / "test_offsets.csv")

metrics_file = pd.read_csv(
    RESULTS_DIR / "corrected78_test_metrics.csv"
)

# Correct CSV metric name
threshold_row = metrics_file.loc[
    metrics_file["Metric"] == "Selected_Threshold",
    "Value"
]

if threshold_row.empty:
    raise ValueError("Selected_Threshold not found in metrics file.")

threshold = float(threshold_row.iloc[0])


# ==========================================
# 3. VERIFY DATA ALIGNMENT
# ==========================================

print("CORRECTED 78-FEATURE PATIENT EVALUATION")
print("=" * 55)

print("Hourly observations:", len(y_true))
print("Hourly predictions:", len(y_pred))
print("Patients:", len(offsets))
print("Prediction threshold:", round(threshold, 4))

if not (len(y_true) == len(y_pred) == len(probabilities)):
    raise ValueError("Hourly arrays have different lengths.")

if len(offsets) == 0:
    raise ValueError("No patient offsets found.")

if int(offsets["start"].iloc[0]) != 0:
    raise ValueError("Patient offsets do not start at zero.")

if int(offsets["end"].iloc[-1]) != len(y_true):
    raise ValueError("Patient offsets do not match array length.")

if not np.array_equal(
    y_pred,
    (probabilities >= threshold).astype(int)
):
    raise ValueError(
        "Saved predictions do not match saved probabilities "
        "and selected threshold."
    )


# ==========================================
# 4. PATIENT-LEVEL EVALUATION
# ==========================================

patient_true = []
patient_pred = []
patient_details = []

for _, row in offsets.iterrows():

    start = int(row["start"])
    end = int(row["end"])

    if start < 0 or end <= start or end > len(y_true):
        raise ValueError(
            f"Invalid patient offsets: {row['patient_id']}"
        )

    actual = y_true[start:end]
    predicted = y_pred[start:end]
    patient_probabilities = probabilities[start:end]

    actual_patient = int(np.any(actual == 1))
    predicted_patient = int(np.any(predicted == 1))

    patient_true.append(actual_patient)
    patient_pred.append(predicted_patient)

    true_indices = np.where(actual == 1)[0]
    alert_indices = np.where(predicted == 1)[0]

    first_true_hour = (
        int(true_indices[0]) if len(true_indices) else None
    )

    first_alert_hour = (
        int(alert_indices[0]) if len(alert_indices) else None
    )

    if first_true_hour is not None and first_alert_hour is not None:
        hours_before_label = first_true_hour - first_alert_hour
    else:
        hours_before_label = None

    early_alert = int(
        first_true_hour is not None
        and first_alert_hour is not None
        and first_alert_hour < first_true_hour
    )

    patient_details.append({
        "patient_id": row["patient_id"],
        "actual_sepsis": actual_patient,
        "predicted_sepsis": predicted_patient,
        "first_positive_label_hour": first_true_hour,
        "first_alert_hour": first_alert_hour,
        "hours_before_first_positive_label": hours_before_label,
        "alert_before_first_positive_label": early_alert,
        "maximum_predicted_probability": float(
            patient_probabilities.max()
        ),
        "hourly_observations": len(actual)
    })


patient_true = np.asarray(patient_true)
patient_pred = np.asarray(patient_pred)


# ==========================================
# 5. PATIENT-LEVEL METRICS
# ==========================================

accuracy = accuracy_score(patient_true, patient_pred)

precision = precision_score(
    patient_true, patient_pred, zero_division=0
)

sensitivity = recall_score(
    patient_true, patient_pred, zero_division=0
)

f1 = f1_score(
    patient_true, patient_pred, zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    patient_true,
    patient_pred,
    labels=[0, 1]
).ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0


# ==========================================
# 6. ALERT TIMING ANALYSIS
# ==========================================

details_df = pd.DataFrame(patient_details)

sepsis_details = details_df[
    details_df["actual_sepsis"] == 1
].copy()

detected_details = sepsis_details[
    sepsis_details["predicted_sepsis"] == 1
].copy()

early_alert_details = sepsis_details[
    sepsis_details["alert_before_first_positive_label"] == 1
].copy()

missed_details = sepsis_details[
    sepsis_details["predicted_sepsis"] == 0
].copy()

alert_offsets = detected_details[
    "hours_before_first_positive_label"
].dropna()


# ==========================================
# 7. PRINT RESULTS
# ==========================================

print("\nPATIENT-LEVEL RESULTS")
print("=" * 55)

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Sensitivity:", round(sensitivity, 4))
print("Specificity:", round(specificity, 4))
print("F1-score:", round(f1, 4))

print("\nPATIENT-LEVEL CONFUSION MATRIX")
print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

print("\nPATIENT COUNTS")
print("Total patients:", len(patient_true))
print("Actual sepsis patients:", int(patient_true.sum()))
print("Actual non-sepsis patients:", int(len(patient_true) - patient_true.sum()))
print("Detected sepsis patients:", int(tp))
print("Missed sepsis patients:", int(fn))
print("Non-sepsis patients with alerts:", int(fp))

print("\nFIRST ALERT TIMING")
print("Detected sepsis patients:", len(detected_details))
print("Alerts before first positive label:", len(early_alert_details))
print(
    "Alerts at or after first positive label:",
    len(detected_details) - len(early_alert_details)
)

if len(alert_offsets) > 0:
    print(
        "Mean hours before first positive label:",
        round(alert_offsets.mean(), 2)
    )
    print(
        "Median hours before first positive label:",
        round(alert_offsets.median(), 2)
    )
    print(
        "Minimum hours before first positive label:",
        int(alert_offsets.min())
    )
    print(
        "Maximum hours before first positive label:",
        int(alert_offsets.max())
    )

print("Sepsis patients without any alert:", len(missed_details))


# ==========================================
# 8. EARLY ALERT TIMING DISTRIBUTION
# ==========================================

early_offsets = early_alert_details[
    "hours_before_first_positive_label"
]

timing_groups = {
    "0-6 hours": int(
        ((early_offsets > 0) & (early_offsets <= 6)).sum()
    ),
    "6-24 hours": int(
        ((early_offsets > 6) & (early_offsets <= 24)).sum()
    ),
    "24-48 hours": int(
        ((early_offsets > 24) & (early_offsets <= 48)).sum()
    ),
    "48-72 hours": int(
        ((early_offsets > 48) & (early_offsets <= 72)).sum()
    ),
    "More than 72 hours": int(
        (early_offsets > 72).sum()
    )
}

print("\nEARLY ALERT TIMING DISTRIBUTION")

for group, count in timing_groups.items():
    print(f"{group}: {count}")


# ==========================================
# 9. SAVE PATIENT-LEVEL RESULTS
# ==========================================

details_df.to_csv(
    RESULTS_DIR / "corrected78_patient_predictions.csv",
    index=False
)

metrics_df = pd.DataFrame([{
    "threshold": threshold,
    "accuracy": accuracy,
    "precision": precision,
    "sensitivity": sensitivity,
    "specificity": specificity,
    "f1_score": f1,
    "total_patients": len(patient_true),
    "actual_sepsis_patients": int(patient_true.sum()),
    "detected_sepsis_patients": int(tp),
    "missed_sepsis_patients": int(fn),
    "false_positive_patients": int(fp),
    "early_alert_patients": len(early_alert_details),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
}])

metrics_df.to_csv(
    RESULTS_DIR / "corrected78_patient_metrics.csv",
    index=False
)

pd.DataFrame([
    {"timing_group": group, "patient_count": count}
    for group, count in timing_groups.items()
]).to_csv(
    RESULTS_DIR / "corrected78_alert_timing.csv",
    index=False
)

print("\nPATIENT-LEVEL RESULTS SAVED")
print("Location:", RESULTS_DIR)

print("\nPATIENT-LEVEL EVALUATION COMPLETED!")
