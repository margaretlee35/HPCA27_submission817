#!/bin/bash
# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
# tab:history_window -> tables/history_window.csv; run policy_cost_table.sh first.
# Per window W (default 1 3 7 14): snapshot pass with W-day features, train.py on
# snapall's split; then history_window_table.py.  Resumes, skipping finished steps.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
step() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
die()  { step "FAILED: $*"; exit 1; }
[ $# -ge 1 ] || set -- 1 3 7 14
[ -s output/test_servers_snapall.txt ] || die "run policy_cost_table.sh first"

window() {
  w=$1
  snap=snapall_w$w
  if [ ! -s output/sim_servers_$snap.csv ]; then
    step "snapshot pass, all servers, $w-day features (tag $snap)"
    $PY simulate.py --emit-snapshots --tag $snap --dimm-swap-min-errors 10 --feature-window $w \
      > output/${snap}_run.log 2>&1 || die "snapshot $snap"
  fi
  if [ ! -s models/due_predictor_$snap.cbm ]; then
    step "train + test predictor (tag $snap)"
    $PY train.py --tag $snap --split 70 15 15 > output/train_$snap.log 2>&1 \
      || die "train $snap"
  fi
  cmp -s output/test_servers_$snap.txt output/test_servers_snapall.txt \
    || die "test split of $snap differs from snapall's"
}

wpids=()
for w in "$@"; do window $w & wpids+=($!); done
for p in "${wpids[@]}"; do wait $p || die "a window failed"; done

# one row per window (+ "all", the whole-history predictor) of test scores
$PY - <<'PYEOF' || die "collect test scores"
import pandas as pd
from pathlib import Path
out = Path("output")
rows = []
for f in sorted(out.glob("predictor_test_scores_snapall*.csv")):
    r = pd.read_csv(f)
    tag = r.loc[0, "tag"]
    r.insert(1, "window", tag.split("_w")[1] if "_w" in tag else "all")
    rows.append(r)
t = pd.concat(rows, ignore_index=True)
t = t.sort_values("window", key=lambda s: s.map(lambda w: 10**9 if w == "all" else int(w)))
t.to_csv(out / "predictor_test_scores_windows.csv", index=False)
PYEOF
$PY history_window_table.py > output/history_window_table.log 2>&1 || die "history_window_table"
step "ALL DONE -> tables/history_window.csv"
