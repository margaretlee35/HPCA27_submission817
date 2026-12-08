# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Which UCE DIMMs a replay covered before their first UCE.

covered_by_<action> is true when that action hit the DIMM strictly before the UCE day; a
server action covers every DIMM on the machine.

    python uce_prevention.py --tag p1_10
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from policy import DIMM, DIMM_PAGECAP, PAGE, SERVER  # noqa: E402
from process_uce.schema import DUE_MONTHS  # noqa: E402

OUT_DIR = HERE / "output"
UCE_CSV = REPO / "process_uce" / "results" / "DDR4_uce.csv"
DIMM_SCOPED = {PAGE, DIMM, DIMM_PAGECAP}
COVER_ACTIONS = [PAGE, DIMM, DIMM_PAGECAP, SERVER]


def load_uce(months):
    """UCE DIMMs in `months`; memory_id "|"-joined, empty for UCE-only."""
    u = pd.read_csv(UCE_CSV, low_memory=False, dtype={"memory_id": str},
                    usecols=["server_id", "memory_id", "ce_match", "uce_date",
                             "first_uce_mon"])
    u["uce_date"] = pd.to_datetime(u["uce_date"])
    return u[u["first_uce_mon"].isin(months)].copy()


def _ids(joined):
    return {int(float(m)) for m in str(joined).split("|") if m}


def mark_prevented(uce, actions):
    by_sid = {server_id: g for server_id, g in actions.groupby("server_id", sort=False)}
    out = []
    for server_id, mids, t in zip(uce["server_id"], uce["memory_id"].fillna(""), uce["uce_date"]):
        kinds = set()
        acts = by_sid.get(server_id)
        if acts is not None:
            prior = acts[acts["date"] < t]
            dimm = _ids(mids)
            covers = prior["action"].eq(SERVER)
            covers |= (prior["action"].isin(DIMM_SCOPED)
                       & prior["memoryids"].fillna("").apply(lambda s: bool(dimm & _ids(s))))
            kinds = set(prior.loc[covers, "action"])
        out.append({f"covered_by_{a}": a in kinds for a in COVER_ACTIONS})
    return pd.concat([uce, pd.DataFrame(out, index=uce.index)], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="the --tag the simulation ran with")
    tag = f"_{p.parse_args().tag}"

    actions = pd.read_csv(OUT_DIR / f"sim_actions{tag}.csv", low_memory=False,
                          dtype={"memoryids": str})
    actions["date"] = pd.to_datetime(actions["date"])
    uce = mark_prevented(load_uce(DUE_MONTHS), actions)

    out = OUT_DIR / f"uce_prevention{tag}.csv"
    uce.to_csv(out, index=False)
    print(f"\nSaved {out}  ({len(uce):,} rows)")


if __name__ == "__main__":
    main()
