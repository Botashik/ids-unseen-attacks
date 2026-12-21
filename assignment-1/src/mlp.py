"""PyTorch MLP intrusion detector and its hand-written training loop (Task 4)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score


class MLP(nn.Module):
    """Feed-forward detector: [Linear -> ReLU -> Dropout] x k -> Linear(1).
    Outputs one logit per flow (attack vs benign)."""

    def __init__(self, n_in: int, hidden=(256, 128, 64), dropout: float = 0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_scores(model: nn.Module, X: np.ndarray, batch: int = 65536) -> np.ndarray:
    """Return attack probabilities for an array of preprocessed flows."""
    model.eval()
    out = []
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    for i in range(0, len(Xt), batch):
        out.append(torch.sigmoid(model(Xt[i:i + batch])))
    return torch.cat(out).numpy()


def train_mlp(X_tr, y_tr, X_va, y_va, *, seed: int, hidden=(256, 128, 64), dropout=0.2,
              lr=1e-3, weight_decay=1e-5, batch_size=2048, max_epochs=40, patience=5,
              pos_weight: float | None = None, verbose=True):
    """Own training loop: Adam + weight decay, BCEWithLogitsLoss(pos_weight),
    early stopping on validation PR-AUC, best checkpoint restored at the end."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)

    Xtr = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32))
    ytr = torch.from_numpy(y_tr.astype(np.float32))
    Xva = torch.from_numpy(np.ascontiguousarray(X_va, dtype=np.float32))
    yva = torch.from_numpy(y_va.astype(np.float32))

    if pos_weight is None:  # ratio of negatives to positives in the TRAINING set
        pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    model = MLP(Xtr.shape[1], hidden, dropout)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": [], "sec": []}
    best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
    n = len(Xtr)
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=g)
        run_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
        train_loss = run_loss / n

        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(Xva[j:j + 65536]) for j in range(0, len(Xva), 65536)])
            val_loss = loss_fn(logits, yva).item()
            val_auc = average_precision_score(y_va, torch.sigmoid(logits).numpy())

        for k, v in zip(hist, (epoch, train_loss, val_loss, val_auc, time.perf_counter() - t0)):
            hist[k].append(v)
        if verbose:
            print(f"epoch {epoch:2d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
                  f"val_PR-AUC {val_auc:.5f}  ({hist['sec'][-1]:.1f}s)")

        if val_auc > best_auc + 1e-5:
            best_auc, best_epoch, bad = val_auc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"early stop: no val PR-AUC gain for {patience} epochs; best epoch {best_epoch}")
                break

    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "best_val_pr_auc": best_auc, "pos_weight": pos_weight,
            "train_seconds": time.perf_counter() - t_start, "epochs_run": epoch}
    return model, hist, info
