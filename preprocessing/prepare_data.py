
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("datasets")
SPLIT_FILE = DATA_DIR / "splits" / "patient_splits.csv"
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Starting corrected preprocessing pipeline...")


# ==========================================
# 2. LOAD PATIENT SPLITS
# ==========================================

split_df = pd.read_csv(SPLIT_FILE)

print("\nPatient split information loaded.")
print(split_df["split"].value_counts())


# ==========================================
# 3. IDENTIFY ORIGINAL FEATURES
# ==========================================

first_file = Path(split_df.iloc[0]["file_path"])
sample_df = pd.read_csv(first_file, sep="|", nrows=0)

ALL_FEATURES = [
    column for column in sample_df.columns
    if column != "SepsisLabel"
]

print("\nOriginal input features:", len(ALL_FEATURES))
print("Target: SepsisLabel")

row_counts = {}


# ==========================================
# 4. INSPECT TRAINING DATA AND
#    ESTIMATE TRAINING MEDIANS
# ==========================================

print("\nInspecting training features...")

training_samples = []

train_df = split_df[
    split_df["split"] == "train"
]

observed_counts = pd.Series(
    0,
    index=ALL_FEATURES,
    dtype=np.int64
)

for i, row in enumerate(train_df.itertuples(), start=1):

    file_path = Path(row.file_path)
    df = pd.read_csv(file_path, sep="|")

    row_counts[str(file_path)] = len(df)

    values = df[ALL_FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    # Count actual observed values before forward filling.
    observed_counts += values.notna().sum().astype(np.int64)

    # Forward-fill using previous observations only.
    values = values.ffill()

    # Sample at most 20 hours per training patient.
    sample = values.sample(
        n=min(20, len(values)),
        random_state=42
    )

    training_samples.append(sample)

    if i % 5000 == 0:
        print(f"Training inspection: {i}/{len(train_df)}")


# Keep only features with at least one actual
# observed value in the training data.
FEATURES = [
    feature for feature in ALL_FEATURES
    if observed_counts[feature] > 0
]

DROPPED_FEATURES = [
    feature for feature in ALL_FEATURES
    if observed_counts[feature] == 0
]

if not FEATURES:
    raise ValueError("No usable training features were found.")

print("\nFeature selection based only on training data:")
print("Retained features:", len(FEATURES))
print("Removed features:", DROPPED_FEATURES)

sampled_training_data = pd.concat(
    training_samples,
    ignore_index=True
)

sampled_training_data = sampled_training_data[FEATURES]

medians = sampled_training_data.median()

# Safety fallback for any feature whose sampled values
# are all missing despite having observed training values.
for feature in FEATURES:

    if pd.isna(medians[feature]):

        raise ValueError(
            f"Could not estimate a training median for {feature}. "
            "Inspect its training observations."
        )

print("\nTraining medians calculated.")


# ==========================================
# 5. PATIENT PROCESSING FUNCTION
# ==========================================

def process_patient(file_path):

    df = pd.read_csv(file_path, sep="|")

    values = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    # Capture missingness before imputation.
    missing_indicators = (
        values.isna().astype(np.float32)
    )

    # Causal forward filling.
    values = values.ffill()

    # Remaining missing values use training medians.
    values = values.fillna(medians)

    if values.isna().any().any():
        raise ValueError(
            f"Unresolved missing values: {file_path}"
        )

    X = values.to_numpy(dtype=np.float32)

    missing = missing_indicators.to_numpy(
        dtype=np.float32
    )

    y = df["SepsisLabel"].to_numpy(
        dtype=np.int8
    )

    return X, missing, y


# ==========================================
# 6. FIT SCALER USING TRAINING DATA ONLY
# ==========================================

print("\nFitting feature scaler...")

scaler = StandardScaler()

for i, row in enumerate(train_df.itertuples(), start=1):

    X, missing, y = process_patient(
        Path(row.file_path)
    )

    scaler.partial_fit(X)

    if i % 5000 == 0:
        print(f"Scaler fitting: {i}/{len(train_df)}")

print("\nScaler fitted successfully.")


# ==========================================
# 7. SAVE PREPROCESSING PARAMETERS
# ==========================================

joblib.dump(
    scaler,
    OUTPUT_DIR / "scaler.pkl"
)

with open(
    OUTPUT_DIR / "medians.json", "w"
) as file:

    json.dump(
        medians.to_dict(),
        file,
        indent=4
    )

FEATURE_NAMES = (
    FEATURES
    + [f"{name}_missing" for name in FEATURES]
)

with open(
    OUTPUT_DIR / "feature_names.json", "w"
) as file:

    json.dump(
        FEATURE_NAMES,
        file,
        indent=4
    )

print("\nSaved preprocessing parameters.")
print("Final model input dimensions:", len(FEATURE_NAMES))


# ==========================================
# 8. PROCESS AND SAVE EACH SPLIT
# ==========================================

for split_name in ["train", "validation", "test"]:

    subset = split_df[
        split_df["split"] == split_name
    ].copy()

    print(f"\nProcessing {split_name.upper()} data...")

    total_rows = 0

    for row in subset.itertuples():

        file_path = Path(row.file_path)
        key = str(file_path)

        if key not in row_counts:

            label_data = pd.read_csv(
                file_path,
                sep="|",
                usecols=["SepsisLabel"]
            )

            row_counts[key] = len(label_data)

        total_rows += row_counts[key]

    X_file = OUTPUT_DIR / f"{split_name}_X.npy"
    y_file = OUTPUT_DIR / f"{split_name}_y.npy"

    X_out = np.lib.format.open_memmap(
        X_file,
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, len(FEATURE_NAMES))
    )

    y_out = np.lib.format.open_memmap(
        y_file,
        mode="w+",
        dtype=np.int8,
        shape=(total_rows,)
    )

    offsets = []
    position = 0

    for i, row in enumerate(subset.itertuples(), start=1):

        file_path = Path(row.file_path)

        X, missing, y = process_patient(file_path)

        X_scaled = scaler.transform(X).astype(
            np.float32
        )

        final_X = np.concatenate(
            [X_scaled, missing],
            axis=1
        )

        end_position = position + len(y)

        X_out[position:end_position] = final_X
        y_out[position:end_position] = y

        offsets.append({
            "patient_id": row.patient_id,
            "start": position,
            "end": end_position,
            "source_set": row.source_set
        })

        position = end_position

        if i % 5000 == 0:
            print(
                f"Processed {i}/{len(subset)} patients"
            )

    X_out.flush()
    y_out.flush()

    pd.DataFrame(offsets).to_csv(
        OUTPUT_DIR / f"{split_name}_offsets.csv",
        index=False
    )

    print(f"{split_name.upper()} saved successfully.")
    print("Hourly observations:", total_rows)
    print("Input features:", len(FEATURE_NAMES))


# ==========================================
# 9. FINAL REPORT
# ==========================================

print("\n================================")
print("CORRECTED PREPROCESSING COMPLETED")
print("================================")

print("Original features:", len(ALL_FEATURES))
print("Retained clinical features:", len(FEATURES))
print("Removed features:", DROPPED_FEATURES)
print("Final features with missingness indicators:",
      len(FEATURE_NAMES))

print("\nSaved files in:", OUTPUT_DIR)

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\nAll preprocessing stages completed!")
