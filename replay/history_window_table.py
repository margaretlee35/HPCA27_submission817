# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""tab:history_window -> tables/history_window.csv.  Run by history_window_table.sh.

ROC-AUC, precision, recall and accuracy come from each window's test scores
(output/predictor_test_scores_windows.csv).  History size is the raw rows the feature
build reads per scored DIMM, relative to the whole history; it reruns the snapshot pass
with the feature build stubbed out, which leaves its decisions unchanged.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate  # noqa: E402
from features import FEATURE_COLS, KEY_COLS  # noqa: E402
from predictor import OUT_DIR  # noqa: E402

TABLES_DIR = HERE / "tables"
WINDOWS = [1, 3, 7, 14]
ORDER = ["all", "14", "7", "3", "1"]          # "all" prints as W = 30
FORMATS = {"auc": "{:.3f}", "precision": "{:.1f}", "recall": "{:.1f}",
           "accuracy": "{:.1f}", "history_size": "{:.2f}"}


def _stub_features(hist, date):
    feats = (hist[["server_id", "memory_id"]].drop_duplicates()
             .reindex(columns=KEY_COLS + FEATURE_COLS))
    feats["date"] = pd.Timestamp(date)
    return feats


def run_window(w, tag):
    hist = OUT_DIR / f"history_{tag}.csv"
    if hist.exists():
        print(f"[skip] {hist.name} exists")
        return hist
    argv = ["simulate.py", "--emit-snapshots", "--tag", tag, "--dimm-swap-min-errors", "10"]
    if w is not None:
        argv += ["--feature-window", str(w)]
    simulate.features_for_day = _stub_features
    sys.argv = argv
    print(f"[run] {' '.join(argv)}", flush=True)
    simulate.main()
    for name in ("snapshots", "daily", "actions", "servers"):
        (OUT_DIR / f"sim_{name}_{tag}.csv").unlink(missing_ok=True)
    return hist


def history_size():
    rows = []
    for w in [None] + WINDOWS:
        d = pd.read_csv(run_window(w, f"hist_w{w or 'all'}"))
        rows.append(dict(window=w or "all", rows_per_dimm=d.hist_rows.sum() / d.dimm_rows.sum()))
    t = pd.DataFrame(rows)
    t["history_size"] = t.rows_per_dimm / t.loc[t.window == "all", "rows_per_dimm"].iloc[0]
    t.to_csv(OUT_DIR / "history_size.csv", index=False)
    return t


def write_table(hs):
    sc = pd.read_csv(OUT_DIR / "predictor_test_scores_windows.csv", dtype={"window": str})
    t = (sc[["window", "auc", "precision", "recall", "accuracy"]]
         .merge(hs.astype({"window": str})[["window", "history_size"]], on="window",
                validate="1:1"))
    for c in ("precision", "recall", "accuracy"):
        t[c] *= 100
    t = t.set_index("window").loc[ORDER]
    printed = pd.DataFrame({"W": [30 if w == "all" else int(w) for w in t.index],
                            **{c: [float(f.format(v)) for v in t[c]]
                               for c, f in FORMATS.items()}})
    TABLES_DIR.mkdir(exist_ok=True)
    printed.to_csv(TABLES_DIR / "history_window.csv", index=False)
    print(f"Saved {TABLES_DIR / 'history_window.csv'}\n{printed.to_string(index=False)}")


if __name__ == "__main__":
    write_table(history_size())
