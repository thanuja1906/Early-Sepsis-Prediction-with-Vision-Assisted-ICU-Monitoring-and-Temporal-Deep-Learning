
from pathlib import Path
import numpy as np
import pandas as pd
import json

DATA_DIR = Path("datasets/processed")

print("VERIFYING PREPROCESSED DATA")

for split in ["train", "validation", "test"]:

    print(f"\n========== {split.upper()} ==========")

    X = np.load(
        DATA_DIR / f"{split}_X.npy",
        mmap_mode="r"
    )

    y = np.load(
        DATA_DIR / f"{split}_y.npy",
        mmap_mode="r"
    )

    offsets = pd.read_csv(
        DATA_DIR / f"{split}_offsets.csv"
    )

    print("Input shape:", X.shape)
    print("Label shape:", y.shape)
    print("Patient count:", len(offsets))

    print("Missing values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    print("Label distribution:")
    print(pd.Series(y).value_counts().to_string())

    print("Positive hourly labels:", int(y.sum()))

    # Check input and target lengths
    assert X.shape[0] == y.shape[0]

    # Check feature count
    assert X.shape[1] == 78

    # Check labels
    assert set(np.unique(y)).issubset({0, 1})

    # Check finite values
    assert np.isfinite(X).all()

    # Check patient boundaries
    assert offsets.iloc[0]["start"] == 0
    assert offsets.iloc[-1]["end"] == len(y)

    assert (
        offsets["end"].iloc[:-1].to_numpy()
        == offsets["start"].iloc[1:].to_numpy()
    ).all()

    assert (
        offsets["end"] > offsets["start"]
    ).all()

    print("Verification: PASSED")


# Verify feature names
with open(DATA_DIR / "feature_names.json") as f:
    feature_names = json.load(f)

print("\nTotal feature names:", len(feature_names))
print("\nALL PREPROCESSED DATA VERIFIED SUCCESSFULLY!")
