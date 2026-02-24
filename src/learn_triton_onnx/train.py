"""Training loop for the MLP classifier.

Key concepts demonstrated
-------------------------
* DataLoader with a TensorDataset for mini-batch training.
* ``model.train()`` / ``model.eval()`` toggling for BatchNorm and Dropout.
* Early stopping based on validation loss.
* Saving the best checkpoint to disk as a standard PyTorch ``.pt`` file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy.typing as npt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from learn_triton_onnx import config
from learn_triton_onnx.data import load
from learn_triton_onnx.model import MLP


def _to_tensor(X: npt.NDArray[Any], y: npt.NDArray[Any], device: torch.device) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(X).to(device),
        torch.from_numpy(y).to(device),
    )


def train(
    n_features: int = config.NUM_FEATURES,
    n_classes: int = config.NUM_CLASSES,
    hidden_dim: int = config.HIDDEN_DIM,
    lr: float = config.LEARNING_RATE,
    epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    model_dir: Path = config.MODEL_DIR,
    patience: int = 20,
) -> MLP:
    """Train the MLP and return the best model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    X_train, y_train = load("train")
    X_val, y_val = load("val")

    train_ds = _to_tensor(X_train, y_train, device)
    val_ds = _to_tensor(X_val, y_val, device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    # ── Model / optimiser / loss ───────────────────────────────────────────────
    model = MLP(n_features, n_classes, hidden_dim).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss()

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimiser.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimiser.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(train_ds)

        # --- validate ---
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logp = model(X_batch)
                val_loss += criterion(logp, y_batch).item() * len(X_batch)
                correct += (logp.argmax(1) == y_batch).sum().item()
        val_loss /= len(val_ds)
        val_acc = correct / len(val_ds)

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs}  "
                f"train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  "
                f"val_acc={val_acc:.4f}"
            )

        # --- early stopping / checkpoint ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), model_dir / "best_model.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Reload best weights before returning
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device))
    print(f"Best model saved to {model_dir / 'best_model.pt'}")
    return model
