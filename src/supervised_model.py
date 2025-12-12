"""
Lightweight PyTorch MLP for LendingClub default prediction.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from torch.utils.data import DataLoader, TensorDataset


class DefaultMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(128, 64), dropout=0.1):
        super().__init__()
        layers = []
        prev = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = dim
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"


def _to_tensor(array: np.ndarray) -> torch.Tensor:
    if not isinstance(array, np.ndarray):
        array = array.toarray()
    return torch.tensor(array, dtype=torch.float32)


def train_model(
    X_train,
    y_train,
    X_val,
    y_val,
    config: TrainConfig = TrainConfig(),
) -> Tuple[DefaultMLP, Dict[str, float]]:
    """
    Train the MLP and return the fitted model plus validation metrics.
    """
    device = torch.device(config.device)
    model = DefaultMLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()

    train_ds = TensorDataset(_to_tensor(X_train), torch.tensor(y_train, dtype=torch.float32))
    val_ds = TensorDataset(_to_tensor(X_val), torch.tensor(y_val, dtype=torch.float32))

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size)

    for _ in range(config.epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        val_logits = []
        val_targets = []
        for xb, yb in val_loader:
            xb = xb.to(device)
            logits = model(xb).cpu().numpy()
            val_logits.append(logits)
            val_targets.append(yb.numpy())
    val_logits = np.concatenate(val_logits)
    val_targets = np.concatenate(val_targets)
    val_probs = 1 / (1 + np.exp(-val_logits))
    auc = metrics.roc_auc_score(val_targets, val_probs)
    f1 = metrics.f1_score(val_targets, (val_probs >= 0.5).astype(int))

    return model, {"val_auc": auc, "val_f1": f1}


def evaluate_model(model: DefaultMLP, X_test, y_test, device: str = "cpu") -> Dict[str, float]:
    """
    Compute AUC and F1 on the test set.
    """
    model.eval()
    tensor_x = _to_tensor(X_test).to(device)
    with torch.no_grad():
        logits = model(tensor_x).cpu().numpy()
    probs = 1 / (1 + np.exp(-logits))
    auc = metrics.roc_auc_score(y_test, probs)
    f1 = metrics.f1_score(y_test, (probs >= 0.5).astype(int))
    return {"test_auc": auc, "test_f1": f1}

