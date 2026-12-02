
from pathlib import Path
import sys

import numpy as np
import torch
import pandas as pd

from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "datasets" / "processed"

MODEL_PATH = (
    ROOT_DIR / "saved_models" / "best_bilstm_corrected78.pth"
)

RESULT_DIR = ROOT_DIR / "evaluation" / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT_DIR))

from models.bilstm_model import BiLSTMSepsisModel
from preprocessing.sequence_dataset import SepsisSequenceDataset


# ==========================================
# 2. CONFIGURATION
# ==========================================

BATCH_SIZE = 256

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("CORRECTED 78-FEATURE MODEL EVALUATION")
print("=" * 55)

print("Device:", DEVICE)


# ==========================================
# 3. LOAD FEATURE INFORMATION
# ==========================================

import json

with open(DATA_DIR / "feature_names.json", "r") as file:
    current_feature_names = json.load(file)


# ==========================================
# 4. LOAD CHECKPOINT
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Corrected model not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

INPUT_SIZE = checkpoint["input_size"]
HIDDEN_SIZE = checkpoint["hidden_size"]
NUM_LAYERS = checkpoint["num_layers"]
DROPOUT = checkpoint["dropout"]
SEQUENCE_LENGTH = checkpoint["sequence_length"]

checkpoint_features = checkpoint["feature_names"]

if INPUT_SIZE != len(current_feature_names):
    raise ValueError(
        "Checkpoint input size does not match preprocessing features."
    )

if checkpoint_features != current_feature_names:
    raise ValueError(
        "Checkpoint feature order does not match current preprocessing."
    )

print("\nCheckpoint configuration")
print("------------------------")
print("Input features:", INPUT_SIZE)
print("Hidden size:", HIDDEN_SIZE)
print("LSTM layers:", NUM_LAYERS)
print("Dropout:", DROPOUT)
print("Sequence length:", SEQUENCE_LENGTH)
print("Best training epoch:", checkpoint["epoch"])
print(
    "Best validation AUPRC:",
    round(checkpoint["best_validation_auprc"], 4)
)


# ==========================================
# 5. CREATE MODEL
# ==========================================

model = BiLSTMSepsisModel(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nCorrected model loaded successfully.")


# ==========================================
# 6. GENERATE PREDICTIONS
# ==========================================

def generate_predictions(split):

    print(f"\nLoading {split.upper()} dataset...")

    dataset = SepsisSequenceDataset(
        data_dir=DATA_DIR,
        split=split,
        sequence_length=SEQUENCE_LENGTH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch_index, (sequences, labels) in enumerate(loader):

            sequences = sequences.to(DEVICE)

            logits = model(sequences)

            probabilities = torch.sigmoid(logits)

            all_labels.extend(
                labels.numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            if (batch_index + 1) % 200 == 0:

                print(
                    f"Processed batches: "
                    f"{batch_index + 1}/{len(loader)}"
                )

    labels = np.asarray(
        all_labels,
        dtype=np.int8
    )

    probabilities = np.asarray(
        all_probabilities,
        dtype=np.float32
    )

    print(f"{split.upper()} predictions completed.")
    print("Total predictions:", len(labels))

    return labels, probabilities


# ==========================================
# 7. VALIDATION EVALUATION
# ==========================================

val_labels, val_probabilities = generate_predictions(
    "validation"
)

val_auprc = average_precision_score(
    val_labels,
    val_probabilities
)

val_auroc = roc_auc_score(
    val_labels,
    val_probabilities
)

# Select threshold using validation data only.

thresholds = np.arange(
    0.05,
    0.96,
    0.01
)

best_threshold = 0.5
best_f1 = -1.0

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    score = f1_score(
        val_labels,
        val_predictions,
        zero_division=0
    )

    if score > best_f1:

        best_f1 = score
        best_threshold = float(threshold)


print("\nVALIDATION RESULTS")
print("=" * 45)

print("Validation AUROC:", round(val_auroc, 4))
print("Validation AUPRC:", round(val_auprc, 4))
print("Selected threshold:", round(best_threshold, 2))
print("Validation F1:", round(best_f1, 4))


# ==========================================
# 8. TEST EVALUATION
# ==========================================

print("\nEvaluating held-out Set B test data...")

test_labels, test_probabilities = generate_predictions(
    "test"
)

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# ==========================================
# 9. CALCULATE TEST METRICS
# ==========================================

test_auroc = roc_auc_score(
    test_labels,
    test_probabilities
)

test_auprc = average_precision_score(
    test_labels,
    test_probabilities
)

accuracy = accuracy_score(
    test_labels,
    test_predictions
)

precision = precision_score(
    test_labels,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    test_labels,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    test_labels,
    test_predictions,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    test_labels,
    test_predictions,
    labels=[0, 1]
).ravel()

sensitivity = (
    tp / (tp + fn)
    if (tp + fn) > 0 else 0
)

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0 else 0
)


# ==========================================
# 10. DISPLAY FINAL RESULTS
# ==========================================

print("\n")
print("=" * 55)
print("CORRECTED 78-FEATURE TEST RESULTS")
print("=" * 55)

print("Selected validation threshold:", round(best_threshold, 2))

print("\nRanking metrics:")
print("Test AUROC:", round(test_auroc, 4))
print("Test AUPRC:", round(test_auprc, 4))

print("\nClassification metrics:")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("Sensitivity:", round(sensitivity, 4))
print("Specificity:", round(specificity, 4))

print("\nConfusion Matrix:")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nClassification Report:")

print(
    classification_report(
        test_labels,
        test_predictions,
        target_names=["No Sepsis", "Sepsis"],
        zero_division=0
    )
)


# ==========================================
# 11. SAVE RESULTS
# ==========================================

results = pd.DataFrame({

    "Metric": [
        "Validation_AUROC",
        "Validation_AUPRC",
        "Validation_F1",
        "Selected_Threshold",
        "Test_AUROC",
        "Test_AUPRC",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Sensitivity",
        "Specificity",
        "True_Negatives",
        "False_Positives",
        "False_Negatives",
        "True_Positives"
    ],

    "Value": [
        val_auroc,
        val_auprc,
        best_f1,
        best_threshold,
        test_auroc,
        test_auprc,
        accuracy,
        precision,
        recall,
        f1,
        sensitivity,
        specificity,
        tn,
        fp,
        fn,
        tp
    ]
})

results.to_csv(
    RESULT_DIR / "corrected78_test_metrics.csv",
    index=False
)

np.save(
    RESULT_DIR / "corrected78_test_probabilities.npy",
    test_probabilities
)

np.save(
    RESULT_DIR / "corrected78_test_labels.npy",
    test_labels
)

np.save(
    RESULT_DIR / "corrected78_test_predictions.npy",
    test_predictions
)

print("\nEvaluation results saved successfully.")

print(
    "Metrics:",
    RESULT_DIR / "corrected78_test_metrics.csv"
)

print("\nCORRECTED MODEL EVALUATION COMPLETED!")
