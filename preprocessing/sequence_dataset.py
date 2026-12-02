
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader


class SepsisSequenceDataset(Dataset):

    def __init__(
        self,
        data_dir,
        split,
        sequence_length=24
    ):

        self.data_dir = Path(data_dir)
        self.split = split
        self.sequence_length = sequence_length

        # Load processed data using memory mapping
        self.X = np.load(
            self.data_dir / f"{split}_X.npy",
            mmap_mode="r"
        )

        self.y = np.load(
            self.data_dir / f"{split}_y.npy",
            mmap_mode="r"
        )

        # Load patient boundaries
        self.offsets = pd.read_csv(
            self.data_dir / f"{split}_offsets.csv"
        )

        self.starts = self.offsets["start"].to_numpy()
        self.ends = self.offsets["end"].to_numpy()

        # Number of hourly observations per patient
        self.lengths = self.ends - self.starts

        # Cumulative patient lengths
        self.cumulative_lengths = np.cumsum(
            self.lengths
        )

        print(f"\n{split.upper()} sequence dataset loaded")
        print("Patients:", len(self.offsets))
        print("Hourly observations:", len(self.y))
        print("Sequence length:", sequence_length)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):

        # Find which patient owns this hourly observation
        patient_index = np.searchsorted(
            self.cumulative_lengths,
            index,
            side="right"
        )

        if patient_index == 0:
            local_index = index
        else:
            local_index = (
                index - self.cumulative_lengths[
                    patient_index - 1
                ]
            )

        patient_start = self.starts[patient_index]

        global_end = patient_start + local_index

        # Select current and preceding observations
        window_start = max(
            patient_start,
            global_end - self.sequence_length + 1
        )

        sequence = np.array(
            self.X[window_start:global_end + 1],
            dtype=np.float32,
            copy=True
        )

        # Left-pad shorter initial sequences
        padding_length = (
            self.sequence_length - len(sequence)
        )

        if padding_length > 0:

            padding = np.repeat(
                sequence[:1],
                padding_length,
                axis=0
            )

            sequence = np.concatenate(
                [padding, sequence],
                axis=0
            )

        # Label belongs to the final hour
        label = int(self.y[global_end])

        return (
            torch.from_numpy(sequence),
            torch.tensor(label, dtype=torch.float32)
        )


# ==========================================
# TEST THE SEQUENCE DATASET
# ==========================================

if __name__ == "__main__":

    data_dir = Path("datasets/processed")

    train_dataset = SepsisSequenceDataset(
        data_dir=data_dir,
        split="train",
        sequence_length=24
    )

    # Load a small batch for testing
    loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    sequences, labels = next(iter(loader))

    print("\n========== SEQUENCE VERIFICATION ==========")

    print("Batch input shape:", sequences.shape)
    print("Batch label shape:", labels.shape)

    print("Input data type:", sequences.dtype)
    print("Label data type:", labels.dtype)

    print("Sample labels:", labels.tolist())

    assert sequences.shape == (4, 24, 80)
    assert labels.shape == (4,)

    assert torch.isfinite(sequences).all()
    assert set(labels.tolist()).issubset({0.0, 1.0})

    print("\nSEQUENCE GENERATION SUCCESSFUL!")
