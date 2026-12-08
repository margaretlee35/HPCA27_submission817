#!/usr/bin/env python3
# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Label process_ce's faults with UCEs and list the UCE DIMMs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from schema import apply_schema, finalize_uce, uce_month

# fault columns this file reads
FAULT_REQUIRED_COLUMNS = ["server_id", "memory_id", "first_error_date"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Label process_ce's faults with UCEs, and write the UCE DIMMs "
            "with their fault match."
        )
    )
    parser.add_argument(
        "--ce-fault",
        type=Path,
        default=Path("../process_ce/results/DDR4_summary.csv"),
        help="Fault CSV from process_ce (one row per faulty device).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the UCE-only labeled output CSV.",
    )
    parser.add_argument(
        "--uce-event",
        type=Path,
        default=Path("data/uce_full.csv"),
        help="Preprocessed UCE event CSV.",
    )
    parser.add_argument(
        "--ddr-generation",
        dest="ddr_gen",
        choices=["DDR4", "DDR5"],
        required=True,
        help="DDR generation to process for this run.",
    )
    return parser


def merge_uce_into_fault(fault: pd.DataFrame, uce: pd.DataFrame) -> pd.DataFrame:
    """Each fault with its DIMM's UCE: has_uce (0/1), uce_date, last_uce_date."""
    missing = [c for c in FAULT_REQUIRED_COLUMNS if c not in fault.columns]
    assert not missing, f"merge_uce_into_fault: fault is missing columns {missing}"
    labels = uce[["server_id", "memory_id", "has_uce", "uce_date", "last_uce_date"]]
    fault = fault.merge(labels, on=["server_id", "memory_id"], how="left")
    fault["has_uce"] = fault["has_uce"].fillna(0).astype(int)
    fault["uce_date"] = pd.to_datetime(fault["uce_date"])
    fault["last_uce_date"] = pd.to_datetime(fault["last_uce_date"])
    return fault


def add_preceding_ce(fault: pd.DataFrame) -> pd.DataFrame:
    """has_preceding_ce = 1 if the fault's first CE is on or before its DIMM's last UCE day."""
    first_ce = pd.to_datetime(fault["first_error_date"])
    return fault.assign(has_preceding_ce=(first_ce <= fault["last_uce_date"]).astype(int))


def label_uce_with_fault(uce: pd.DataFrame, labeled_fault: pd.DataFrame) -> pd.DataFrame:
    """ce_match = CE+UCE if a fault on the DIMM has a CE on or before the last UCE."""
    preceding = labeled_fault.groupby(["server_id", "memory_id"], as_index=False)["has_preceding_ce"].max()
    uce = uce.merge(preceding, on=["server_id", "memory_id"], how="left")
    uce["ce_match"] = uce["has_preceding_ce"].eq(1).map({True: "CE+UCE", False: "UCE-only"})
    uce = uce.drop(columns=["last_uce_date", "has_uce", "has_preceding_ce"])
    return finalize_uce(uce)


def label_fault_with_uce(fault: pd.DataFrame, uce: pd.DataFrame) -> pd.DataFrame:
    fault = merge_uce_into_fault(fault, uce)
    fault = add_preceding_ce(fault)
    return fault.drop(columns="last_uce_date")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    fault = pd.read_csv(args.ce_fault)
    uce_event = pd.read_csv(args.uce_event)
    fault, uce = apply_schema(fault, uce_event, args.ddr_gen)

    labeled_fault = label_fault_with_uce(fault, uce)
    labeled_uce = label_uce_with_fault(uce, labeled_fault)

    gen = args.ce_fault.stem.removesuffix("_summary")
    labeled_fault_csv = args.output.with_name(f"{gen}_fault.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for df, path in ((labeled_uce, args.output), (labeled_fault, labeled_fault_csv)):
        df["first_uce_mon"] = uce_month(df["uce_date"])
        df.to_csv(path, index=False)
        print(f"Saved {len(df)} rows to {path}")


if __name__ == "__main__":
    main()
