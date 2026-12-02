
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "datasets" / "processed"
MODEL_PATH = ROOT_DIR / "saved_models" / "best_bilstm.pth"
RESULT_DIR = ROOT_DIR / "evaluation" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT_DIR))

from models.bilstm_model import BiLSTMSepsisModel
from preprocessing.sequence_dataset import SepsisSequenceDataset


# ==========================================
# CONFIGURATION
# ==========================================

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("SEPSIS MODEL - THRESHOLD ANALYSIS")
print("=" * 50)

# ==========================================
# LOAD MODEL
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = BiLSTMSepsisModel(
    input_size=80,
    hidden_size=64,
    num_layers=2,
    dropout=0.3
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Trained model loaded successfully.")


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

dataset = SepsisSequenceDataset(
    data_dir=DATA_DIR,
    split="validation",
    sequence_length=SEQUENCE_LENGTH
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# GENERATE VALIDATION PROBABILITIES
# ==========================================

all_labels = []
all_probabilities = []

print("\nGenerating validation predictions...")

with torch.no_grad():

    for batch_index, (sequences, labels) in enumerate(loader):

        sequences = sequences.to(DEVICE)

        logits = model(sequences)

        probabilities = torch.sigmoid(logits)

        all_labels.extend(labels.numpy())

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        if (batch_index + 1) % 200 == 0:
            print(
                f"Processed {batch_index + 1}/{len(loader)} batches"
            )

y_true = np.asarray(all_labels).astype(int)
y_prob = np.asarray(all_probabilities)

print("\nValidation predictions completed.")

print("Total observations:", len(y_true))
print("Positive observations:", int(y_true.sum()))
print("Positive prevalence:", round(y_true.mean(), 4))

print("Validation AUROC:", round(
    roc_auc_score(y_true, y_prob), 4
))

print("Validation AUPRC:", round(
    average_precision_score(y_true, y_prob), 4
))


# ==========================================
# THRESHOLD ANALYSIS
# ==========================================

thresholds = sorted(
    set(
        [round(x, 2) for x in np.arange(0.10, 1.00, 0.05)]
        + [0.85, 0.90, 0.95]
    )
)

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    sensitivity = recall_score(
        y_true, y_pred, zero_division=0
    )

    specificity = (
        tn / (tn + fp) if (tn + fp) > 0 else 0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1_Score": f1,
        "True_Positives": tp,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Negatives": tn,
        "Predicted_Positive_Percent": (
            100 * y_pred.mean()
        )
    })


# ==========================================
# DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print("=" * 100)

display_columns = [
    "Threshold",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F1_Score",
    "Predicted_Positive_Percent"
]

print(
    results_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# BEST THRESHOLDS ON VALIDATION
# ==========================================

best_f1_row = results_df.loc[
    results_df["F1_Score"].idxmax()
]

print("\nBEST VALIDATION F1 THRESHOLD")
print("=" * 45)

print("Threshold:", best_f1_row["Threshold"])
print("F1-score:", round(best_f1_row["F1_Score"], 4))
print("Sensitivity:", round(best_f1_row["Sensitivity"], 4))
print("Precision:", round(best_f1_row["Precision"], 4))


# ==========================================
# SAVE RESULTS
# ==========================================

output_path = RESULT_DIR / "validation_threshold_analysis.csv"

results_df.to_csv(
    output_path,
    index=False
)

print("\nThreshold analysis saved:")
print(output_path)

print("\nTHRESHOLD ANALYSIS COMPLETED!")
