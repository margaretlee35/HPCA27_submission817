#!/bin/bash
# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
# tab:policy_cost -> tables/policy_cost.csv; resumes, skipping steps whose output exists.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
SPLIT=${SPLIT:-"70 15 15"}
SNAP=snapall
step() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
die()  { step "FAILED: $*"; exit 1; }
mkdir -p output models

# 1. snapshots
if [ ! -s output/sim_snapshots_$SNAP.csv ]; then
  step "snapshot pass: all servers (tag $SNAP)"
  $PY simulate.py --emit-snapshots --tag $SNAP --dimm-swap-min-errors 10 \
    > output/${SNAP}_run.log 2>&1 || die "snapshot $SNAP"
fi

# 2. train
if [ ! -s models/due_predictor_$SNAP.cbm ]; then
  step "train + test predictor (split $SPLIT)"
  $PY train.py --tag $SNAP --split $SPLIT > output/train_$SNAP.log 2>&1 \
    || die "train"
fi
thr=$($PY -c "import json; print(json.load(open('models/due_predictor_$SNAP.json'))['due_prob_min'])")
n=$(wc -l < output/test_servers_$SNAP.txt)
step "test servers: $n, operating threshold $thr"
K="--keep-servers output/test_servers_$SNAP.txt"
M="--model models/due_predictor_$SNAP.cbm --due-prob-min $thr"

# 3. table runs
run() {
  local tag=$1; shift
  if [ -s output/uce_prevention_$tag.csv ]; then step "skip $tag (done)"; return; fi
  step "simulate $tag: $*"
  $PY simulate.py --tag $tag "$@" $K > output/$tag.log 2>&1 || die "simulate $tag"
  $PY uce_prevention.py --tag $tag > output/uce_$tag.log 2>&1 || die "uce_prevention $tag"
}
ROWS=(
  "Baseline|p2|--policy 2"
  "Baseline + predictor|p5|--policy 5 $M"
  "Baseline + page offlining|p4a|--policy 4"
  "Ours -- platform-agnostic|p1all|--policy 1 --server-out-all-cpus"
  "Ours|p1|--policy 1"
  "Ours + predictor|p3n|--policy 3 $M"
)
SPECS=()
for bar in 10 100; do
  for row in "${ROWS[@]}"; do
    IFS='|' read -r label tag flags <<< "$row"
    run ${tag}_$bar $flags --dimm-swap-min-errors $bar
    SPECS+=("$bar:$label:${tag}_$bar")
  done
done

# 4. table
step "table"
$PY policy_cost_table.py --per 1000 --server-h 2 --rows "${SPECS[@]}" \
  > output/table.log 2>&1 || die "policy_cost_table"
step "ALL DONE -> tables/policy_cost.csv"
