"""Shared helpers (no TensorFlow import here)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parent            # = your DATASET / project folder
RES = ROOT / "research_results"
OUT = RES / "final_pipeline"
OUT.mkdir(parents=True, exist_ok=True)
MASTER = OUT / "master_table.csv"                 # created by 00_build_master_table.py

CLASSES = ["Black Rot", "Esca", "Healthy", "Leaf Blight"]
LABEL_COL = "Verified_Folder_Label"               # ground truth = folder label
JSON_COL = "Original_Metadata_Label"              # label stored in the original JSON
LIGHT = "Environmental_Conditions.Lighting"
WEATHER = "Environmental_Conditions.Weather"
VINEYARD = "Location.Vineyard"
TIME = "Environmental_Conditions.Time_of_Capture"
DEVICE = "Device_Specifications.Device_Name"


def load_all() -> pd.DataFrame:
    if not MASTER.exists():
        raise SystemExit("master_table.csv not found - run:  python 00_build_master_table.py")
    df = pd.read_csv(MASTER)
    df = df.sort_values("Image_ID").reset_index(drop=True)
    assert df["Image_ID"].is_unique, "Image_ID must be unique"
    for col in (LABEL_COL, JSON_COL):
        bad = set(df[col]) - set(CLASSES)
        if bad:
            raise ValueError(f"Unexpected labels in {col}: {bad}")
    return df


def encode(series) -> np.ndarray:
    return pd.Categorical(series, categories=CLASSES).codes.astype("int32")


def feature_path(backbone: str, size: int, flip_tta: bool = False) -> Path:
    tag = "_tta" if flip_tta else ""
    return OUT / "features" / f"{backbone}_{size}{tag}.npz"


def capture_hour(df: pd.DataFrame) -> pd.Series:
    """Local capture hour from strings like 2023-06-15T17:35:00+05:30."""
    return pd.to_numeric(df[TIME].astype(str).str.slice(11, 13), errors="coerce")


def meta_matrix(df: pd.DataFrame) -> np.ndarray:
    """One-hot lighting + weather (fixed category lists)."""
    cols = []
    for col in (LIGHT, WEATHER):
        for c in sorted(df[col].dropna().unique()):
            cols.append((df[col] == c).astype("float32").to_numpy())
    return np.stack(cols, axis=1)


def make_splits(vineyards, seed, n_folds=7, n_val=4):
    """Leave-vineyards-out folds (28 vineyards -> 7 folds x 4 test vineyards;
    4 validation and 20 training vineyards per fold)."""
    rng = np.random.RandomState(seed)
    v = np.array(sorted(vineyards))
    rng.shuffle(v)
    for k, test_v in enumerate(np.array_split(v, n_folds)):
        test_set = set(test_v)
        rest = [x for x in v if x not in test_set]
        val_v = list(rng.choice(rest, n_val, replace=False))
        train_v = [x for x in rest if x not in set(val_v)]
        yield k, train_v, val_v, list(test_v)


def metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASSES)), average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p,
            "macro_recall": r, "macro_f1": f,
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)}


def df_to_md(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
