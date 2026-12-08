# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""As-of-day DIMM features and DUE labels.

process_ce's classifier run with observation_end = today, reduced from device locations
to DIMMs.  Importing this module caps the threads dask, swifter and CatBoost take.
"""
import os
import sys
from collections import Counter
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import swifter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "process_ce"))
from classify import classify_fault_by_device  # noqa: E402
from process_uce.schema import DUE_MONTHS  # noqa: E402

# --- thread caps (SIM_MAX_WORKERS) ---------------------------------------------
MAX_WORKERS = max(1, int(os.environ.get("SIM_MAX_WORKERS", "4")))
swifter.set_defaults(progress_bar=False, dask_threshold=float("inf"),
                     scheduler="threads", npartitions=MAX_WORKERS)
dask.config.set(scheduler="threads", num_workers=MAX_WORKERS)

DIMM_KEYS = ["server_id", "memory_id"]
KEY_COLS = DIMM_KEYS + ["date"]

# --- fault features ------------------------------------------------------------
SUM_COLS = ["loc_cnt", "err_cnt_total", "day_cnt", "day_span", "err_cnt_last_day"]
MAX_COLS = ["max_err_cnt_per_day", "day_cnt_over_span", "avg_err_cnt_per_day"]
REPLACE_COLS = ["logical_fmode", "physical_fmode", "temporal_ftype", "rank_id", "device_id"]
COL_MID_LO, COL_MID_HI, EM_CAP = 256, 768, 8.0

FAULT_GROUPS = {
    "err_burden": ["loc_cnt", "err_cnt_total", "err_cnt_last_day",
                   "err_cnt_last_day_agg_dimm", "max_err_cnt_per_day",
                   "avg_err_cnt_per_day"],
    "temporal":   ["day_cnt", "day_span", "day_cnt_over_span"],
    "fault_cat":  ["logical_fmode", "physical_fmode", "temporal_ftype"],
    "intra_dimm": ["multi_rank", "multi_device", "is_pin_lane"],
    "scope":      ["n_dimms_affected"],
    "em":         ["em_ratio"],
}
DEVICE_COLS = ["rank_id", "device_id"]

FEATURE_COLS = [c for cols in FAULT_GROUPS.values() for c in cols] + DEVICE_COLS
CAT_COLS = REPLACE_COLS


def _replace_value(vals):
    """Most common value, ties by first appearance."""
    v = [x for x in vals if pd.notna(x)]
    return Counter(v).most_common(1)[0][0] if v else np.nan


def _pin_lane(g):
    """1 when every rank of the DIMM fails at the same device set."""
    by_rank = g.groupby("rank_id")["device_id"].apply(frozenset)
    return int(len(by_rank) > 1 and by_rank.nunique() == 1)


def _em_ratio(cells):
    """Edge / middle column-address ratio, on col % 1024."""
    c = pd.to_numeric(pd.Series(list(cells)), errors="coerce").dropna().astype(int) % 1024
    if c.empty:
        return np.nan
    mid = int(((c >= COL_MID_LO) & (c < COL_MID_HI)).sum())
    edge = len(c) - mid
    return float(min(edge / mid, EM_CAP)) if mid else (EM_CAP if edge else 0.0)


def dimm_rows(loc, raw, date):
    """DIMM feature rows from the device-location frame `loc` and the raw rows `raw`."""
    if len(loc) == 0:
        return pd.DataFrame(columns=KEY_COLS + FEATURE_COLS)

    by_dimm = loc.groupby(DIMM_KEYS, sort=False)
    agg = {c: "sum" for c in SUM_COLS if c in loc.columns}
    agg.update({c: "max" for c in MAX_COLS if c in loc.columns})
    out = by_dimm.agg(agg)
    for c in REPLACE_COLS:
        if c in loc.columns:
            out[c] = by_dimm[c].agg(_replace_value)

    if {"last_error_date", "err_cnt_last_day"} <= set(loc.columns):
        last = by_dimm["last_error_date"].transform("max")
        on_last = loc[loc["last_error_date"] == last]
        out["err_cnt_last_day_agg_dimm"] = on_last.groupby(DIMM_KEYS)["err_cnt_last_day"].sum()
    else:
        out["err_cnt_last_day_agg_dimm"] = out.get("err_cnt_last_day", np.nan)

    g = raw.groupby(DIMM_KEYS, sort=False)
    out["multi_rank"] = (g["rank_id"].nunique() > 1).astype(int)
    out["multi_device"] = (g["device_id"].nunique() > 1).astype(int)
    out["is_pin_lane"] = g.apply(_pin_lane, include_groups=False)
    out["em_ratio"] = g["col"].agg(_em_ratio)
    out["n_dimms_affected"] = out.index.get_level_values("server_id").map(
        loc.groupby("server_id")["memory_id"].nunique())

    out = out.reset_index()
    out["date"] = pd.Timestamp(date)
    for c in FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out[KEY_COLS + FEATURE_COLS]


def features_for_day(hist, date):
    """One day's DIMM feature rows from the accumulated raw rows `hist`."""
    if len(hist) == 0:
        return pd.DataFrame(columns=KEY_COLS + FEATURE_COLS)
    loc = classify_fault_by_device(hist, pd.Timestamp(date))
    return dimm_rows(loc, hist, date)


def label_snapshots(snap, uce_csv, months=DUE_MONTHS):
    """first_due and y = 1 if the DIMM's first DUE is strictly after the snapshot date."""
    u = pd.read_csv(uce_csv, low_memory=False, dtype={"memory_id": str},
                    usecols=["server_id", "memory_id", "uce_date", "first_uce_mon"])
    u = u[u.first_uce_mon.isin(list(months)) & u.memory_id.notna()]
    u = u.assign(memory_id=u.memory_id.str.split("|")).explode("memory_id")
    u["memory_id"] = u.memory_id.astype(int)
    first = (u.assign(t=pd.to_datetime(u.uce_date).dt.normalize())
              .groupby(["server_id", "memory_id"])["t"].min())

    snap = snap.copy()
    snap["first_due"] = pd.MultiIndex.from_arrays([snap.server_id, snap.memory_id]).map(first)
    snap["y"] = (snap.first_due.notna() & (snap.first_due > snap.date)).astype(int)
    return snap
