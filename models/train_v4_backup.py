
from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import average_precision_score, roc_auc_score

# --------------------------------------------------
# PROJECT ROOT
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from models.bilstm_model import BiLSTMSepsisModel
from preprocessing.sequence_dataset import SepsisSequenceDataset


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# CONFIGURATION - V4
# --------------------------------------------------

DATA_DIR = ROOT_DIR / "datasets" / "processed"
MODEL_DIR = ROOT_DIR / "saved_models"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256
EPOCHS = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0

HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3

PATIENCE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "best_bilstm_v4.pth"
HISTORY_PATH = RESULTS_DIR / "v4_training_history.csv"


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

print("EARLY SEPSIS PREDICTION - V4")
print("============================")

print("Device:", DEVICE)

print("\nLoading training dataset...")

train_dataset = SepsisSequenceDataset(
    data_dir=DATA_DIR,
    split="train",
    sequence_length=SEQUENCE_LENGTH
)

print("Training sequences:", len(train_dataset))

print("\nLoading validation dataset...")

val_dataset = SepsisSequenceDataset(
    data_dir=DATA_DIR,
    split="validation",
    sequence_length=SEQUENCE_LENGTH
)

print("Validation sequences:", len(val_dataset))


# --------------------------------------------------
# VERIFY PATIENT LENGTHS
# --------------------------------------------------

patient_lengths = train_dataset.lengths.astype(np.int64)

if np.any(patient_lengths <= 0):
    raise ValueError("Invalid patient sequence length detected.")

if int(patient_lengths.sum()) != len(train_dataset):
    raise ValueError(
        "Patient lengths do not match training dataset size."
    )

print("\nPatient distribution")
print("--------------------")
print("Number of patients:", len(patient_lengths))
print("Shortest patient sequence:", patient_lengths.min())
print("Longest patient sequence:", patient_lengths.max())
print("Total hourly observations:", patient_lengths.sum())


# --------------------------------------------------
# PATIENT-BALANCED SAMPLING
# --------------------------------------------------

# Each patient's total sampling weight is approximately equal.
# Each hourly observation receives 1 / patient_length.

patient_weights = 1.0 / patient_lengths

sample_weights = np.repeat(
    patient_weights,
    patient_lengths
)

if len(sample_weights) != len(train_dataset):
    raise ValueError("Sampling weights do not match dataset length.")

train_generator = torch.Generator()
train_generator.manual_seed(SEED)

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(train_dataset),
    replacement=True,
    generator=train_generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# CREATE V4 MODEL
# --------------------------------------------------

model = BiLSTMSepsisModel(
    input_size=80,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

print("\nV4 Model Configuration")
print("----------------------")
print("Hidden size:", HIDDEN_SIZE)
print("LSTM layers:", NUM_LAYERS)
print("Dropout:", DROPOUT)
print("Parameters:", sum(p.numel() for p in model.parameters()))


# --------------------------------------------------
# HANDLE CLASS IMBALANCE
# --------------------------------------------------

train_labels = np.load(
    DATA_DIR / "train_y.npy",
    mmap_mode="r"
)

positive_count = int(np.sum(train_labels))
negative_count = len(train_labels) - positive_count

if positive_count == 0:
    raise ValueError("No positive labels found in training data.")

pos_weight_value = negative_count / positive_count

print("\nClass Distribution")
print("------------------")
print("Negative labels:", negative_count)
print("Positive labels:", positive_count)
print("Positive class weight:", round(pos_weight_value, 2))

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [pos_weight_value],
        dtype=torch.float32,
        device=DEVICE
    )
)


# --------------------------------------------------
# OPTIMIZER
# --------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for sequences, labels in loader:

            sequences = sequences.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(sequences)

            loss = criterion(outputs, labels)

            probabilities = torch.sigmoid(outputs)

            total_loss += loss.item() * len(labels)

            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    avg_loss = total_loss / len(loader.dataset)

    all_labels = np.asarray(all_labels)
    all_probabilities = np.asarray(all_probabilities)

    auprc = average_precision_score(
        all_labels,
        all_probabilities
    )

    auroc = roc_auc_score(
        all_labels,
        all_probabilities
    )

    return avg_loss, auprc, auroc


# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

best_auprc = -1.0
epochs_without_improvement = 0

history = []

print("\nStarting V4 training...")
print("Patient-balanced sampling enabled.\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for batch_index, (sequences, labels) in enumerate(train_loader):

        sequences = sequences.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(sequences)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(labels)

        if (batch_index + 1) % 200 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    train_loss = total_loss / len(train_loader.dataset)

    val_loss, val_auprc, val_auroc = evaluate(
        model,
        val_loader
    )

    history.append({
        "epoch": epoch + 1,
        "training_loss": train_loss,
        "validation_loss": val_loss,
        "validation_auprc": val_auprc,
        "validation_auroc": val_auroc
    })

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss:    {train_loss:.4f}")
    print(f"Validation Loss:  {val_loss:.4f}")
    print(f"Validation AUPRC: {val_auprc:.4f}")
    print(f"Validation AUROC: {val_auroc:.4f}")

    # Save the best checkpoint using validation AUPRC.

    if val_auprc > best_auprc:

        best_auprc = val_auprc
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_auprc": best_auprc,
                "input_size": 80,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "sequence_length": SEQUENCE_LENGTH,
                "sampling_strategy": "patient_balanced",
                "seed": SEED
            },
            CHECKPOINT_PATH
        )

        print("Best V4 model saved:", CHECKPOINT_PATH)

    else:

        epochs_without_improvement += 1

    # Save history after every epoch, so progress is preserved.

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break

    print("-" * 45)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nV4 TRAINING COMPLETED")
print("=====================")
print("Best validation AUPRC:", round(best_auprc, 4))
print("Checkpoint:", CHECKPOINT_PATH)
print("Training history:", HISTORY_PATH)
