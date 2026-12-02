
from pathlib import Path
import pandas as pd

split_file = Path("datasets/splits/patient_splits.csv")

df = pd.read_csv(split_file)

print("========== SPLIT VERIFICATION ==========")

# Check duplicate patients
print("\nDuplicate patient IDs:", df["patient_id"].duplicated().sum())

# Check duplicate file paths
print("Duplicate file paths:", df["file_path"].duplicated().sum())

# Check whether files exist
missing_files = sum(
    not Path(path).exists()
    for path in df["file_path"]
)

print("Missing patient files:", missing_files)

# Check split distribution
print("\nSplit distribution:")
print(df["split"].value_counts().to_string())

# Check sepsis distribution
print("\nSepsis distribution:")
print(
    df.groupby("split")["has_sepsis"]
    .agg(["count", "sum"])
    .to_string()
)

# Check source-set distribution
print("\nSource dataset distribution:")
print(
    pd.crosstab(df["source_set"], df["split"])
)

if (
    df["patient_id"].duplicated().sum() == 0
    and df["file_path"].duplicated().sum() == 0
    and missing_files == 0
):
    print("\nSUCCESS: Patient split verification passed!")
else:
    print("\nWARNING: Please investigate the verification results.")
