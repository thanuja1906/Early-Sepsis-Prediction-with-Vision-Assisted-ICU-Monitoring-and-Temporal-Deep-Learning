
from pathlib import Path
import sys
import random
import json
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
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
# CONFIGURATION - V5B
# --------------------------------------------------

DATA_DIR = ROOT_DIR / "datasets" / "processed"
MODEL_DIR = ROOT_DIR / "saved_models"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256
EPOCHS = 10

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.001

HIDDEN_SIZE = 32
NUM_LAYERS = 1
DROPOUT = 0.5

PATIENCE = 2
GRADIENT_CLIP = 1.0

INPUT_SIZE = 78

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "best_bilstm_corrected78.pth"
HISTORY_PATH = RESULTS_DIR / "corrected78_training_history.csv"


# --------------------------------------------------
# FEATURE VALIDATION
# --------------------------------------------------

with open(DATA_DIR / "feature_names.json", "r") as f:
    feature_names = json.load(f)

if len(feature_names) != INPUT_SIZE:
    raise ValueError(
        f"Expected {INPUT_SIZE} features, found {len(feature_names)}"
    )

print("Total input features:", len(feature_names))
print("Missingness indicators:", sum(
    name.endswith("_missing") for name in feature_names
))


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

print("\nEARLY SEPSIS PREDICTION - V5B")
print("==============================")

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
# STANDARD SHUFFLED SAMPLING
# --------------------------------------------------

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# CREATE MODEL
# --------------------------------------------------

model = BiLSTMSepsisModel(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

parameter_count = sum(
    p.numel() for p in model.parameters()
)

print("\nV5B Model Configuration")
print("-----------------------")
print("Input features:", INPUT_SIZE)
print("Hidden size:", HIDDEN_SIZE)
print("LSTM layers:", NUM_LAYERS)
print("Dropout:", DROPOUT)
print("Weight decay:", WEIGHT_DECAY)
print("Learning rate:", LEARNING_RATE)
print("Parameters:", parameter_count)


# --------------------------------------------------
# CLASS IMBALANCE
# --------------------------------------------------

train_labels = np.load(
    DATA_DIR / "train_y.npy",
    mmap_mode="r"
)

positive_count = int(np.sum(train_labels))
negative_count = len(train_labels) - positive_count

if positive_count == 0:
    raise ValueError("No positive labels found.")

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
# VALIDATION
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
            all_probabilities.extend(probabilities.cpu().numpy())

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
# TRAINING
# --------------------------------------------------

best_auprc = -1.0
best_epoch = 0
best_model_state = None

epochs_without_improvement = 0
history = []

print("Starting corrected 78-feature BiLSTM training...")
print("EtCO2 excluded using training-only feature selection.")
print("Standard shuffled sampling enabled.")
print("Dropout and weight decay regularization enabled.\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for batch_index, (sequences, labels) in enumerate(train_loader):

        sequences = sequences.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(sequences)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP
        )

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

    if val_auprc > best_auprc:

        best_auprc = val_auprc
        best_epoch = epoch + 1

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

        print("New best V5B model identified.")

    else:

        epochs_without_improvement += 1

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break

    print("-" * 45)


# --------------------------------------------------
# SAVE BEST CHECKPOINT
# --------------------------------------------------

if best_model_state is None:
    raise RuntimeError("No valid V5B checkpoint was produced.")

torch.save(
    {
        "epoch": best_epoch,
        "model_state_dict": best_model_state,
        "best_validation_auprc": best_auprc,
        "input_size": INPUT_SIZE,
        "feature_names": feature_names,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "sequence_length": SEQUENCE_LENGTH,
        "sampling_strategy": "standard_shuffle",
        "weight_decay": WEIGHT_DECAY,
        "learning_rate": LEARNING_RATE,
        "positive_class_weight": pos_weight_value,
        "seed": SEED
    },
    CHECKPOINT_PATH
)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nCORRECTED 78-FEATURE TRAINING COMPLETED")
print("======================")
print("Best epoch:", best_epoch)
print("Best validation AUPRC:", round(best_auprc, 4))
print("Checkpoint:", CHECKPOINT_PATH)
print("Training history:", HISTORY_PATH)
