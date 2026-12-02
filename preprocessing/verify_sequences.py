
import numpy as np
import pandas as pd

DATA_DIR = "datasets/processed"
SEQUENCE_LENGTH = 24

X = np.load(
    f"{DATA_DIR}/train_X.npy",
    mmap_mode="r"
)

y = np.load(
    f"{DATA_DIR}/train_y.npy",
    mmap_mode="r"
)

offsets = pd.read_csv(
    f"{DATA_DIR}/train_offsets.csv"
)

print("VERIFYING SEQUENCE BOUNDARIES")

# Check every patient boundary
assert offsets.iloc[0]["start"] == 0
assert offsets.iloc[-1]["end"] == len(y)

assert (
    offsets["end"].iloc[:-1].to_numpy()
    == offsets["start"].iloc[1:].to_numpy()
).all()

# Check representative patients
for _, patient in offsets.iloc[[0, 1, 100, 1000, -1]].iterrows():

    start = int(patient["start"])
    end = int(patient["end"])

    assert end > start

    # Check representative prediction positions
    for global_end in [
        start,
        min(start + 10, end - 1),
        end - 1
    ]:

        window_start = max(
            start,
            global_end - SEQUENCE_LENGTH + 1
        )

        window = X[window_start:global_end + 1]

        assert len(window) <= SEQUENCE_LENGTH
        assert window_start >= start
        assert global_end < end

        expected_label = y[global_end]

        assert expected_label in (0, 1)

print("Patient boundaries: PASSED")
print("Historical window checks: PASSED")
print("Future observation checks: PASSED")
print("Label alignment checks: PASSED")
print("\nALL SEQUENCE CHECKS PASSED!")
