"""Training and prediction helpers."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import ECGNetRR


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(X, F, y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(F), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_model(X, F, y, cfg, seed=42):
    """Train a fresh model for a FIXED number of epochs."""
    device = get_device()
    torch.manual_seed(seed)
    mcfg, tcfg = cfg["model"], cfg["train"]
    model = ECGNetRR(channels=tuple(mcfg["channels"]), dropout=mcfg["dropout"]).to(device)

    counts = np.bincount(y, minlength=5).clip(min=1)
    weights = (counts.sum() / (5 * counts)) ** 0.5          # rare classes count more, but not extremely
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    loader = make_loader(X, F, y, tcfg["batch_size"], shuffle=True)

    for epoch in range(tcfg["epochs"]):
        model.train()
        for xb, fb, yb in loader:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb, fb), yb).backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict(model, X, F, batch_size=1024):
    """Returns raw class scores, shape (beats, 5)."""
    device = next(model.parameters()).device
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).unsqueeze(1).to(device)
        fb = torch.from_numpy(F[i:i + batch_size]).to(device)
        outs.append(model(xb, fb).cpu())
    return torch.cat(outs)