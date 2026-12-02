
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("datasets")

records = []

for folder in ["training_setA", "training_setB"]:

    files = sorted((DATASET_DIR / folder).rglob("*.psv"))

    print(f"\nCollecting patients from {folder}...")

    for i, file in enumerate(files, start=1):

        df = pd.read_csv(file, sep="|", usecols=["SepsisLabel"])

        has_sepsis = int((df["SepsisLabel"] == 1).any())

        records.append({
            "patient_id": file.stem,
            "file_path": str(file),
            "source_set": folder,
            "has_sepsis": has_sepsis
        })

        if i % 5000 == 0:
            print(f"Processed {i}/{len(files)}")

data = pd.DataFrame(records)

# Separate the two cohorts
set_a = data[data["source_set"] == "training_setA"].copy()
set_b = data[data["source_set"] == "training_setB"].copy()

# Split Set A into training and validation
train, validation = train_test_split(
    set_a,
    test_size=0.20,
    random_state=42,
    stratify=set_a["has_sepsis"]
)

train = train.copy()
validation = validation.copy()
set_b = set_b.copy()

train["split"] = "train"
validation["split"] = "validation"
set_b["split"] = "test"

# Combine the patient-level split information
final_data = pd.concat(
    [train, validation, set_b],
    ignore_index=True
)

# Save split information
output_dir = DATASET_DIR / "splits"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "patient_splits.csv"
final_data.to_csv(output_file, index=False)

print("\n========== PATIENT SPLIT REPORT ==========")

for split in ["train", "validation", "test"]:

    subset = final_data[final_data["split"] == split]

    print(f"\n{split.upper()}")
    print("Total patients:", len(subset))
    print("Sepsis patients:", subset["has_sepsis"].sum())
    print("Non-sepsis patients:", (subset["has_sepsis"] == 0).sum())

print("\nSplit file saved to:", output_file)
print("\nPatient-level splitting completed!")
