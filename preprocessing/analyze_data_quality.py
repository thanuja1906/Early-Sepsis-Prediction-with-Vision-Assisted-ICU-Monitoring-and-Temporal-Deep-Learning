
from pathlib import Path
import pandas as pd
import numpy as np

DATASET_DIR = Path("datasets")

feature_missing = None
total_rows = 0
patient_lengths = []
positive_patients = 0
positive_hours = 0

for folder in ["training_setA", "training_setB"]:

    files = sorted((DATASET_DIR / folder).rglob("*.psv"))

    print(f"\nChecking {folder}...")

    for i, file in enumerate(files, start=1):

        df = pd.read_csv(file, sep="|")

        if feature_missing is None:
            feature_missing = pd.Series(
                0, index=df.columns, dtype="int64"
            )

        feature_missing += df.isna().sum()

        total_rows += len(df)
        patient_lengths.append(len(df))

        labels = df["SepsisLabel"]
        positive_hours += int(labels.sum())

        if (labels == 1).any():
            positive_patients += 1

        if i % 5000 == 0:
            print(f"Processed {i}/{len(files)}")

print("\n========== DATA QUALITY REPORT ==========")

print("\nTotal patient records:", len(patient_lengths))
print("Total hourly observations:", total_rows)
print("Patients with sepsis:", positive_patients)

print("\nPatient record length (hours):")
print("Minimum:", min(patient_lengths))
print("Median:", np.median(patient_lengths))
print("Maximum:", max(patient_lengths))

print("\nMissing values by column (top 15):")

missing_percentage = (
    feature_missing / total_rows * 100
).sort_values(ascending=False)

print(
    missing_percentage.head(15).round(2).to_string()
)

print("\nHourly positive sepsis labels:", positive_hours)

print("\nData quality analysis completed!")
print("\n========== ALL FEATURE MISSINGNESS ==========")

for column, percentage in missing_percentage.items():
    print(f"{column:20s}: {percentage:6.2f}% missing")
