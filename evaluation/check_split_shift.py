
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "processed"

with open(DATA / "feature_names.json") as f:
    feature_names = json.load(f)

splits = ["train", "validation", "test"]

print("\nDATASET DISTRIBUTION DIAGNOSTIC")
print("=" * 65)

summary = []

loaded = {}

for split in splits:

    X = np.load(DATA / f"{split}_X.npy", mmap_mode="r")
    y = np.load(DATA / f"{split}_y.npy", mmap_mode="r")
    offsets = pd.read_csv(DATA / f"{split}_offsets.csv")

    lengths = offsets["end"].to_numpy() - offsets["start"].to_numpy()

    patient_positive = 0

    for start, end in zip(
        offsets["start"].to_numpy(),
        offsets["end"].to_numpy()
    ):
        if np.any(y[start:end] == 1):
            patient_positive += 1

    summary.append({
        "split": split,
        "patients": len(offsets),
        "sepsis_patients": patient_positive,
        "patient_sepsis_rate": patient_positive / len(offsets),
        "hours": len(y),
        "positive_hours": int(np.sum(y)),
        "hourly_positive_rate": float(np.mean(y)),
        "median_patient_hours": float(np.median(lengths)),
        "mean_patient_hours": float(np.mean(lengths))
    })

    loaded[split] = X

print("\n1. PATIENT AND LABEL DISTRIBUTION")
print(pd.DataFrame(summary).to_string(index=False))


# --------------------------------------------------
# FEATURE DISTRIBUTION
# --------------------------------------------------

print("\n\n2. CLINICAL FEATURE DISTRIBUTION")
print("=" * 65)

train_X = loaded["train"]
val_X = loaded["validation"]
test_X = loaded["test"]

feature_results = []

for i, name in enumerate(feature_names[:40]):

    train_mean = float(np.mean(train_X[:, i]))
    val_mean = float(np.mean(val_X[:, i]))
    test_mean = float(np.mean(test_X[:, i]))

    train_std = float(np.std(train_X[:, i]))
    test_std = float(np.std(test_X[:, i]))

    feature_results.append({
        "feature": name,
        "train_mean": train_mean,
        "validation_mean": val_mean,
        "test_mean": test_mean,
        "train_std": train_std,
        "test_std": test_std,
        "mean_difference": abs(test_mean - train_mean)
    })

feature_df = pd.DataFrame(feature_results)

print("\nLargest standardized feature mean differences:")
print(
    feature_df.sort_values(
        "mean_difference",
        ascending=False
    ).head(15).to_string(index=False)
)


# --------------------------------------------------
# MISSINGNESS DISTRIBUTION
# --------------------------------------------------

print("\n\n3. FEATURE MISSINGNESS DISTRIBUTION")
print("=" * 65)

missing_results = []

for i, name in enumerate(feature_names[40:], start=40):

    train_rate = float(np.mean(train_X[:, i]))
    val_rate = float(np.mean(val_X[:, i]))
    test_rate = float(np.mean(test_X[:, i]))

    missing_results.append({
        "feature": name.replace("_missing", ""),
        "train_missing_rate": train_rate,
        "validation_missing_rate": val_rate,
        "test_missing_rate": test_rate,
        "absolute_difference": abs(test_rate - train_rate)
    })

missing_df = pd.DataFrame(missing_results)

print("\nLargest missingness differences:")
print(
    missing_df.sort_values(
        "absolute_difference",
        ascending=False
    ).head(15).to_string(index=False)
)


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

output = ROOT / "evaluation" / "results"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(summary).to_csv(
    output / "split_distribution_summary.csv",
    index=False
)

feature_df.to_csv(
    output / "feature_distribution_comparison.csv",
    index=False
)

missing_df.to_csv(
    output / "missingness_distribution_comparison.csv",
    index=False
)

print("\nDIAGNOSTIC COMPLETED")
print("Reports saved in:", output)
