
from pathlib import Path
import pandas as pd

print("Starting dataset inspection...")

DATASET_DIR = Path("datasets")

for folder in ["training_setA", "training_setB"]:
    folder_path = DATASET_DIR / folder

    # Search for patient files in all subfolders
    files = sorted(folder_path.rglob("*.psv"))

    print(f"\n{'=' * 45}")
    print(f"{folder}")
    print(f"{'=' * 45}")
    print("Number of patient files:", len(files))

    if not files:
        print("No patient files found!")
        continue

    # Inspect one sample patient
    sample_file = files[0]
    df = pd.read_csv(sample_file, sep="|")

    print("Sample patient:", sample_file.name)
    print("Total hourly records:", len(df))
    print("Number of columns:", len(df.columns))
    print("Sepsis label counts:")
    print(df["SepsisLabel"].value_counts().to_string())

print("\nDataset inspection completed!")
