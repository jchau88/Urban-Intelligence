import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np

from model import TaxiDriverClassifier
from extract_feature import load_data

# ── Hyperparameters ──────────────────────────────────────────────────────────
DATA_PATTERN = "./data/data_5drivers/*.csv"
MODEL_SAVE_PATH = "best_model.pt"

INPUT_DIM   = 17      # number of features per time step
OUTPUT_DIM  = 5       # number of drivers (plates 0-4)
BATCH_SIZE  = 64
EPOCHS      = 60
LR          = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE    = 12      # early-stopping patience
# ─────────────────────────────────────────────────────────────────────────────

if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    device = torch.device("cpu")
    print("Using CPU")


class TaxiDriverDataset(Dataset):
    """
    Dataset class for Taxi Driver Classification.
    """
    def __init__(self, X, y, device):
        # Convert labels to 0-indexed (in case plates are not 0-4)
        unique_labels = sorted(np.unique(y))
        label_map = {v: i for i, v in enumerate(unique_labels)}
        y_mapped = np.array([label_map[yi] for yi in y], dtype=np.int64)

        self.X = torch.tensor(X, dtype=torch.float32).to(device)
        self.y = torch.tensor(y_mapped, dtype=torch.long).to(device)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train(model, optimizer, criterion, train_loader, device):
    """
    Runs one epoch and returns loss and accuracy.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    train_loss = total_loss / total
    train_acc  = correct / total
    return train_loss, train_acc


def evaluate(model, criterion, test_loader, device):
    """
    Evaluate the model on test_loader. Returns (loss, accuracy).
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * len(y_batch)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

    return total_loss / total, correct / total


def train_model():
    """
    Main training entry point.
    """
    # Load data 
    print(f"Loading data from: {DATA_PATTERN}")
    X, y = load_data(DATA_PATTERN)
    print(f"Total samples: {X.shape[0]}, features: {X.shape[2]}, seq_len: {X.shape[1]}")

    # Train / Validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}  Val: {len(X_val)}")

    train_dataset = TaxiDriverDataset(X_train, y_train, device)
    val_dataset   = TaxiDriverDataset(X_val,   y_val,   device)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

    # Model, optimizer, scheduler 
    model = TaxiDriverClassifier(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        cnn_channels=64,
        lstm_hidden=128,
        lstm_layers=2,
        dropout=0.3,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    # Training loop
    best_val_acc  = 0.0
    patience_ctr  = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train(model, optimizer, criterion, train_loader, device)
        val_loss,   val_acc   = evaluate(model, criterion, val_loader, device)
        scheduler.step()

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}]  "
            f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_ctr = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  ✓ Saved best model (val_acc={best_val_acc:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    print(f"\nTraining complete. Best Val Accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {MODEL_SAVE_PATH}")
