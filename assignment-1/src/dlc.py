"""Shared helpers for DLC Assignment 1 (CIC-IDS2017, leakage-free IDS).

Everything that is reused by more than one notebook lives here so that the
notebooks stay short and every step is defined exactly once.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix,
                             precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ---------------------------------------------------------------- paths ----
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = Path(os.environ.get("CICIDS_DIR", ROOT / "data" / "raw" / "MachineLearningCVE"))
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _p in (DATA_PROC, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42  # global seed for NumPy, scikit-learn and PyTorch

FILES = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Mon",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tue",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Thu-AM",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Thu-PM",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Fri-AM",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Fri-PM-PortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "Fri-PM-DDoS",
}
DAY_ORDER = list(FILES.values())

# Init window sizes use -1 as a sentinel for "not observed"; we keep that
# information as a flag column before clipping negatives to 0.
SENTINEL_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


# ------------------------------------------------------------- loading -----
def load_raw(data_dir: Path | str = DATA_RAW) -> pd.DataFrame:
    """Load the eight CSVs, strip column names, read numerics as float32,
    keep the source file in a `day` column."""
    data_dir = Path(data_dir)
    frames = []
    for fname, day in FILES.items():
        path = data_dir / fname
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: "float32" for c in header if c.strip() != "Label"}
        df = pd.read_csv(path, dtype=dtypes, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        df["day"] = day
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["day"] = pd.Categorical(df["day"], categories=DAY_ORDER, ordered=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("Label", "label_fixed", "y", "day")]


def fix_label(s: pd.Series) -> pd.Series:
    """Repair the broken dash in the web-attack labels ('Web Attack \ufffd Brute Force')."""
    s = s.astype(str).str.strip()
    s = s.str.replace(r"Web Attack\s*[^\x00-\x7f]+\s*", "Web Attack - ", regex=True)
    return s


def identical_column_pairs(df: pd.DataFrame, cols: list[str]) -> list[tuple[str, str]]:
    """Return (kept, duplicate) pairs of columns whose values are identical row by row.
    Hashing each column first makes this O(n_cols) instead of O(n_cols^2) full compares."""
    hashes = {}
    pairs = []
    for c in cols:
        h = pd.util.hash_pandas_object(df[c], index=False).sum()
        if h in hashes:
            first = hashes[h]
            if df[first].equals(df[c]):
                pairs.append((first, c))
                continue
        hashes.setdefault(h, c)
    return pairs


# --------------------------------------------------- stateless cleaning -----
def stateless_clean(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise steps that learn nothing from the data (safe before the split):
    +/-inf -> NaN, sentinel flags for -1 window sizes, negatives clipped at 0."""
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in SENTINEL_COLS:
        if c in X.columns:
            X[c + "_missing"] = (X[c] < 0).astype("float32")
    num = X.columns
    X[num] = X[num].clip(lower=0)
    return X


def row_hashes(X: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(X, index=False)


# ------------------------------------------------ learned preprocessing -----
def make_preprocessor() -> Pipeline:
    """Every step that learns from data. Fit on the training split only."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),          # learns medians
        ("drop_constant", VarianceThreshold(threshold=0.0)),    # learns which cols are constant
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # stateless
        ("scale", StandardScaler()),                            # learns mean / std
    ])


# ---------------------------------------------------------------- metrics --
def threshold_max_f1(y_true, scores) -> float:
    """Decision rule used for every model: threshold that maximises F1 on validation."""
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.nanargmax(f1)])


def all_metrics(y_true, scores, threshold) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, scores),
        "ROC-AUC": roc_auc_score(y_true, scores),
        "F1": f1_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "FPR": fp / (fp + tn),
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


# ------------------------------------------------------------ split I/O ----
def load_splits():
    """Load the arrays written by notebook 02 (already preprocessed, fit on train)."""
    d = {}
    for s in ("train", "val", "test"):
        z = np.load(DATA_PROC / f"{s}.npz", allow_pickle=True)
        d[s] = {k: z[k] for k in z.files}
    return d
