
from pathlib import Path
import pandas as pd

DATASET_DIR = Path("datasets")

for folder in ["training_setA", "training_setB"]:

    files = sorted((DATASET_DIR / folder).rglob("*.psv"))

    total_patients = len(files)
    positive_patients = 0
    negative_patients = 0
    total_hours = 0
    positive_hours = 0

    print(f"\nAnalyzing {folder}...")
    
    for i, file in enumerate(files, start=1):
        df = pd.read_csv(file, sep="|")

        labels = df["SepsisLabel"]
        total_hours += len(df)
        positive_hours += int(labels.sum())

        if (labels == 1).any():
            positive_patients += 1
        else:
            negative_patients += 1

        if i % 5000 == 0:
            print(f"Processed {i}/{total_patients} patients")

    print(f"\nResults for {folder}:")
    print("Total patients:", total_patients)
    print("Patients with sepsis:", positive_patients)
    print("Patients without sepsis:", negative_patients)
    print("Total hourly records:", total_hours)
    print("Hourly positive labels:", positive_hours)

print("\nFull dataset label analysis completed!")
