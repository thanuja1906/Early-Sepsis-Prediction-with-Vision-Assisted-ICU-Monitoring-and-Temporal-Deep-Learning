
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch

from models.bilstm_model import BiLSTMSepsisModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "best_bilstm_corrected78.pth"
SCALER_PATH = PROJECT_ROOT / "datasets" / "processed" / "scaler.pkl"
MEDIANS_PATH = PROJECT_ROOT / "datasets" / "processed" / "medians.json"
FEATURES_PATH = PROJECT_ROOT / "datasets" / "processed" / "feature_names.json"

DEFAULT_THRESHOLD = 0.88
DEVICE = torch.device("cpu")


class ClinicalSepsisPredictor:

    def __init__(self, threshold=DEFAULT_THRESHOLD):

        self.threshold = threshold

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        self.feature_names = checkpoint["feature_names"]
        self.sequence_length = checkpoint["sequence_length"]

        self.base_features = self.feature_names[:39]
        self.missing_features = self.feature_names[39:]

        with open(FEATURES_PATH, "r") as file:
            saved_features = json.load(file)

        with open(MEDIANS_PATH, "r") as file:
            self.medians = json.load(file)

        self.scaler = joblib.load(SCALER_PATH)

        if self.feature_names != saved_features:
            raise ValueError("Checkpoint and preprocessing feature names do not match.")

        if len(self.base_features) != 39:
            raise ValueError("Expected exactly 39 clinical features.")

        if len(self.missing_features) != 39:
            raise ValueError("Expected exactly 39 missingness indicators.")

        if len(self.scaler.mean_) != 39:
            raise ValueError("Scaler must contain 39 features.")

        if len(self.medians) != 39:
            raise ValueError("Median file must contain 39 features.")

        self.model = BiLSTMSepsisModel(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
            dropout=checkpoint["dropout"]
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(DEVICE)
        self.model.eval()

        print("Clinical sepsis model loaded successfully.")
        print("Input features:", checkpoint["input_size"])
        print("Sequence length:", self.sequence_length)
        print("Hidden size:", checkpoint["hidden_size"])
        print("Number of layers:", checkpoint["num_layers"])

    def preprocess(self, measurements):

        if isinstance(measurements, dict):
            measurements = [measurements]

        df = pd.DataFrame(measurements)

        # Keep the exact feature order used during training.
        df = df.reindex(columns=self.base_features)

        # Convert invalid and infinite values to missing values.
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan)

        # Record missingness before imputation.
        missingness = df.isna().astype(np.float32)

        # Use only previous observations to fill missing values.
        df = df.ffill()

        # Use training-set medians for remaining missing values.
        df = df.fillna(self.medians)

        if df.isna().any().any():
            raise ValueError("Missing values remain after preprocessing.")

        # Apply the saved training scaler.
        scaled_values = self.scaler.transform(df)

        # Append missingness indicators without scaling them.
        combined = np.concatenate(
            [scaled_values, missingness.to_numpy()],
            axis=1
        )

        return combined.astype(np.float32)

    def predict(self, measurements):

        processed = self.preprocess(measurements)

        # Use the most recent 24 hourly observations.
        sequence = processed[-self.sequence_length:]

        # Match the left-padding method used during training.
        if len(sequence) < self.sequence_length:
            padding_count = self.sequence_length - len(sequence)

            padding = np.repeat(
                sequence[0:1],
                padding_count,
                axis=0
            )

            sequence = np.concatenate(
                [padding, sequence],
                axis=0
            )

        input_tensor = torch.tensor(
            sequence,
            dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = self.model(input_tensor)
            score = torch.sigmoid(logits).item()

        return {
            "model_score": round(score, 4),
            "model_score_percentage": round(score * 100, 2),
            "threshold": self.threshold,
            "status": (
                "Above selected threshold"
                if score >= self.threshold
                else "Below selected threshold"
            ),
            "observations_used": min(
                len(processed),
                self.sequence_length
            )
        }


if __name__ == "__main__":

    predictor = ClinicalSepsisPredictor()

    print("\nClinical inference module is ready.")
    print("Waiting for patient measurements.")
