# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""The DUE predictor: training pieces for train.py and `DuePredictor` for simulate.py.

Label (features.label_snapshots): y = 1 if the DIMM's first DUE is after the snapshot day.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import CAT_COLS, FEATURE_COLS, MAX_WORKERS, label_snapshots  # noqa: E402

OUT_DIR = HERE / "output"
MODEL_DIR = HERE / "models"
DEFAULT_MODEL = MODEL_DIR / "due_predictor.cbm"
UCE_CSV = HERE.parent / "process_uce" / "results" / "DDR4_uce.csv"
RANDOM_STATE = 42
THRESHOLDS = tuple(round(t, 3) for t in np.arange(0.001, 1.0, 0.001))


def _pool(frame, features, cat_cols, y=None):
    X = frame[features].copy()
    for c in cat_cols:
        X[c] = X[c].fillna("missing").astype(str)
    return Pool(X, y, cat_features=[features.index(c) for c in cat_cols])


def load(tag):
    """Labelled snapshots of sim_snapshots<tag>.csv."""
    snap = pd.read_csv(OUT_DIR / f"sim_snapshots{tag}.csv", low_memory=False,
                       parse_dates=["date"])
    return label_snapshots(snap, UCE_CSV)


def fit(train, val):
    """(model, val probabilities, val labels); positives weighted neg/pos."""
    y, yv = train.y.to_numpy(), val.y.to_numpy()
    pos = int((y == 1).sum())
    spw = (int((y == 0).sum()) / pos) if pos else 1.0
    clf = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6,
                             scale_pos_weight=spw, eval_metric="AUC",
                             random_seed=RANDOM_STATE, verbose=0,
                             allow_writing_files=False, thread_count=MAX_WORKERS)
    clf.fit(_pool(train, FEATURE_COLS, CAT_COLS, y))
    p = clf.predict_proba(_pool(val, FEATURE_COLS, CAT_COLS))[:, 1]
    return clf, p, yv


def pick_threshold(p, y, target_recall):
    """Largest threshold in THRESHOLDS with recall >= target_recall (else the smallest)."""
    pos = max(int((y == 1).sum()), 1)
    ok = [t for t in THRESHOLDS if int(((p >= t) & (y == 1)).sum()) / pos >= target_recall]
    return float(max(ok)) if ok else float(THRESHOLDS[0])


class DuePredictor:
    """p(future DUE) per row, with the columns pinned by the model's .json sidecar."""

    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_MODEL)
        self.model = CatBoostClassifier()
        self.model.load_model(str(self.path))
        meta = json.loads(self.path.with_suffix(".json").read_text())
        self.features, self.cat_cols = meta["features"], meta["cat_cols"]

    def score(self, frame):
        return self.model.predict_proba(_pool(frame, self.features, self.cat_cols),
                                        thread_count=MAX_WORKERS)[:, 1]
