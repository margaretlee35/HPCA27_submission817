# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Train the DUE predictor on a stratified train / tune / test split of every simulated
server; pick the threshold on tune; score test.

    python train.py --tag snapall --split 70 15 15
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import CAT_COLS, FEATURE_COLS  # noqa: E402
from process_uce.schema import DUE_MONTHS  # noqa: E402
from predictor import (MODEL_DIR, OUT_DIR, RANDOM_STATE, UCE_CSV,  # noqa: E402
                       DuePredictor, fit, load, pick_threshold)

TARGET_RECALL = 0.95


def metrics(y, prob, thr):
    yhat = (prob >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    return dict(auc=roc_auc_score(y, prob),
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                accuracy=float((yhat == y).mean()))


def split_servers(sids, due_sids, frac):
    """{train, tune, test} -> set of sids, stratified on has-a-DUE."""
    srv = pd.DataFrame({"server_id": sorted(sids)})
    srv["has_due"] = srv.server_id.isin(due_sids)
    f_tr, f_tu, f_te = (f / sum(frac) for f in frac)
    rest, te = train_test_split(srv, test_size=f_te, random_state=RANDOM_STATE,
                                stratify=srv.has_due)
    tr, tu = train_test_split(rest, test_size=f_tu / (f_tr + f_tu),
                              random_state=RANDOM_STATE, stratify=rest.has_due)
    parts = {"train": set(tr.server_id), "tune": set(tu.server_id), "test": set(te.server_id)}
    assert sum(len(s) for s in parts.values()) == len(srv)
    return parts


def _simulated(tag):
    return set(pd.read_csv(OUT_DIR / f"sim_servers{tag}.csv", usecols=["server_id"])["server_id"])


def _due_servers():
    u = pd.read_csv(UCE_CSV, low_memory=False, usecols=["server_id", "first_uce_mon"])
    return set(u.loc[u.first_uce_mon.isin(DUE_MONTHS), "server_id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="snapall", help="the --tag the snapshot pass used")
    ap.add_argument("--split", type=float, nargs=3, default=[70, 15, 15],
                    metavar=("TRAIN", "TUNE", "TEST"))
    args = ap.parse_args()
    tag = f"_{args.tag}"
    MODEL_DIR.mkdir(exist_ok=True)

    snap = load(tag)
    parts = split_servers(_simulated(tag), _due_servers(), args.split)
    train, tune, test = (snap[snap.server_id.isin(parts[k])].reset_index(drop=True)
                         for k in ("train", "tune", "test"))

    clf, p, yv = fit(train, tune)
    thr = pick_threshold(p, yv, TARGET_RECALL)

    mpath = MODEL_DIR / f"due_predictor{tag}.cbm"
    clf.save_model(str(mpath))
    mpath.with_suffix(".json").write_text(json.dumps(
        {"features": FEATURE_COLS, "cat_cols": CAT_COLS,
         "split": args.split, "train_servers": len(parts["train"]),
         "tune_servers": len(parts["tune"]), "test_servers": len(parts["test"]),
         "target_recall": TARGET_RECALL, "due_prob_min": thr,
         "threshold_chosen_on": "tune split (disjoint from test)"}, indent=1))
    (OUT_DIR / f"test_servers{tag}.txt").write_text("\n".join(sorted(parts["test"])) + "\n")

    prob = DuePredictor(mpath).score(test)
    row = dict(tag=args.tag, threshold=thr, **metrics(test["y"].to_numpy(), prob, thr))
    pd.DataFrame([row]).to_csv(OUT_DIR / f"predictor_test_scores{tag}.csv", index=False)
    print(f"\nSaved {mpath}, output/test_servers{tag}.txt, "
          f"output/predictor_test_scores{tag}.csv")


if __name__ == "__main__":
    main()
