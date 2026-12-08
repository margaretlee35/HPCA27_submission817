#!/usr/bin/env python3
# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Per-DIMM proactive swap candidates from the labelled faults."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

# PROACTIVE_SWAP_CUTOFF: end of the CE window; a last CE day on or after it may be
# the log's end, not the DIMM's.  e.g. 15 CE, last CE 1 week before: candidate;
# 15 CE, last CE on the cutoff day: not
from schema import PROACTIVE_SWAP_CUTOFF

DIMM = ["server_id", "memory_id"]
FAULT_REQUIRED_COLUMNS = DIMM + ["has_uce", "uce_date", "last_error_date", "err_cnt_last_day",
                                 "error_date", "err_cnt_per_day"]
MIN_DAILY_CE = 10


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(
        "Collapse process_uce's labelled faults to one row per DIMM and flag the "
        "proactive swap candidates."))
    parser.add_argument("labeled_fault", type=Path,
                        help="<gen>_fault.csv from process_uce.py.")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Path to write the per-DIMM CSV.")
    return parser


def flatten_nested(nested: str) -> list:
    try:
        stack = [ast.literal_eval(str(nested))]
    except (ValueError, SyntaxError):
        return []
    out = []
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
        else:
            out.append(item)
    return out


def max_daily_ce_before_uce(fault: pd.DataFrame) -> pd.Series:
    """DUE DIMM: max daily CE before its first UCE"""
    due = fault.loc[fault["has_uce"].eq(1)]
    days, counts = due["error_date"].map(flatten_nested), due["err_cnt_per_day"].map(flatten_nested)
    aligned = days.str.len().eq(counts.str.len())
    per_day = (due.loc[aligned, DIMM + ["uce_date"]]
               .assign(day=days[aligned], ce=counts[aligned])
               .explode(["day", "ce"]))
    per_day["day"] = pd.to_datetime(per_day["day"])
    per_day["ce"] = pd.to_numeric(per_day["ce"])
    per_day = per_day.loc[per_day["day"] < per_day["uce_date"]]
    return per_day.groupby(DIMM + ["day"])["ce"].sum().groupby(DIMM).max()


def ce_on_last_day(fault: pd.DataFrame) -> pd.Series:
    """DIMM: CE count on its last CE day"""
    last = fault.groupby(DIMM)["last_error_date"].transform("max")
    on_last = fault["err_cnt_last_day"].where(fault["last_error_date"].eq(last), 0)
    return on_last.groupby([fault[c] for c in DIMM]).sum()


def flag_swap_candidates(fault: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FAULT_REQUIRED_COLUMNS if c not in fault.columns]
    assert not missing, f"flag_swap_candidates: fault is missing columns {missing}"
    fault = fault.assign(uce_date=pd.to_datetime(fault["uce_date"]),
                         last_error_date=pd.to_datetime(fault["last_error_date"]))
    dimm = fault.groupby(DIMM, sort=False).agg(has_uce=("has_uce", "max"),
                                               last_error_date=("last_error_date", "max"))
    before_uce = max_daily_ce_before_uce(fault).reindex(dimm.index)
    last_day = ce_on_last_day(fault).reindex(dimm.index)
    dimm["proactive_swap_cand"] = np.where(
        dimm["has_uce"].eq(1),
        before_uce.ge(MIN_DAILY_CE),
        last_day.ge(MIN_DAILY_CE) & dimm["last_error_date"].lt(PROACTIVE_SWAP_CUTOFF),
    ).astype(int)
    return dimm[["has_uce", "proactive_swap_cand"]].reset_index()


def main() -> None:
    args = build_parser().parse_args()
    dimm = flag_swap_candidates(pd.read_csv(args.labeled_fault, usecols=FAULT_REQUIRED_COLUMNS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dimm.to_csv(args.output, index=False)
    print(f"Saved {len(dimm)} rows to {args.output}")


if __name__ == "__main__":
    main()
