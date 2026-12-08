# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""tab:policy_cost -> tables/policy_cost.csv.  Run by policy_cost_table.sh.

Per run: DIMMs replaced, servers out, pages, and the expected DUEs caught, each CE+UCE
DIMM credited to the strongest action that covered it.  Every count and hour is rescaled
to --per servers; all columns go to output/policy_cost_runs.csv.

    node-hours = swaps * DIMM_SWAP_H + servers out * server_h + uncaught * (L + DIMM_SWAP_H)
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "output"
TABLES_DIR = HERE / "tables"

DIMM_SWAP_H = 2.0
SERVER_REPAIR_H = 72.0
CATCH_P = {"server": 0.75, "dimm": 0.75, "dimm_pagecap": 0.75, "page": 0.26}
CATCH_ORDER = sorted(CATCH_P, key=CATCH_P.get, reverse=True)
LOST_HOURS = [5.0, 50.0, 500.0]     # L: compute lost to an uncaught DUE


def one_run(tag, server_h):
    daily = pd.read_csv(OUT_DIR / f"sim_daily_{tag}.csv").iloc[-1]
    simulated = set(pd.read_csv(OUT_DIR / f"sim_servers_{tag}.csv")["server_id"])
    u = pd.read_csv(OUT_DIR / f"uce_prevention_{tag}.csv", low_memory=False)
    u = u[(u["ce_match"] == "CE+UCE") & (u["server_id"].isin(simulated))]

    claimed = pd.Series(False, index=u.index)
    parts, caught = {}, 0.0
    for m in CATCH_ORDER:
        mine = u[f"covered_by_{m}"].fillna(False).astype(bool) & ~claimed
        parts[m] = int(mine.sum())
        caught += CATCH_P[m] * parts[m]
        claimed |= mine

    swaps = int(daily["dimms_replaced_cum"]) + int(daily["dimms_superseded_cum"])
    acts = pd.read_csv(OUT_DIR / f"sim_actions_{tag}.csv", usecols=["d_dimm", "d_dimm_pagecap"])
    swaps_dimm = int(acts["d_dimm"].clip(lower=0).sum())
    swaps_pagecap = int(acts["d_dimm_pagecap"].clip(lower=0).sum())
    assert swaps_dimm + swaps_pagecap == swaps, tag
    out = int(daily["servers_out_of_service_cum"])
    uncaught = len(u) - caught
    row = dict(run=tag, servers=len(simulated),
               swaps=swaps, swaps_pagecap=swaps_pagecap, swaps_dimm=swaps_dimm,
               servers_out=out, pages=int(daily["pages_retired_cum"]),
               total_ce_uce=len(u), **{f"by_{m}": parts[m] for m in CATCH_ORDER},
               caught=round(caught, 1), uncaught=round(uncaught, 1))
    for h in LOST_HOURS:
        row[f"hours_lost{int(h)}"] = round(swaps * DIMM_SWAP_H + out * server_h
                                           + uncaught * (h + DIMM_SWAP_H))
    return row


def rescale(t, per):
    t = t.copy()
    factor = per / t["servers"]
    for c in (["swaps", "swaps_pagecap", "swaps_dimm", "servers_out", "pages",
               "total_ce_uce", "caught", "uncaught"]
              + [f"by_{m}" for m in CATCH_ORDER]
              + [f"hours_lost{int(h)}" for h in LOST_HOURS]):
        t[c] = (t[c] * factor).round(1)
    t["servers"] = per
    return t


def paper_table(t, specs):
    """The table as printed; page_limit empty for a policy that retires no pages."""
    by_tag = t.set_index("run")
    rows = []
    for thr, label, tag in specs:
        r = by_tag.loc[tag]
        rows.append({"T_CE": int(thr), "policy": label,
                     "dimms_replaced": round(r["swaps"], 1),
                     "page_limit": round(r["swaps_pagecap"], 1) if r["pages"] else None,
                     **{f"node_hours_{int(h)}": int(round(r[f"hours_lost{int(h)}"]))
                        for h in LOST_HOURS}})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="+", required=True, metavar="T_CE:LABEL:TAG",
                   help="one table row per run, in order")
    p.add_argument("--per", type=int, required=True, metavar="N",
                   help="rescale to a fleet of N servers")
    p.add_argument("--server-h", type=float, default=SERVER_REPAIR_H, metavar="H",
                   help=f"hours a server outage costs (default: {SERVER_REPAIR_H:g})")
    args = p.parse_args()
    specs = [r.split(":", 2) for r in args.rows]

    t = rescale(pd.DataFrame([one_run(tag, args.server_h) for _, _, tag in specs]), args.per)
    t.to_csv(OUT_DIR / "policy_cost_runs.csv", index=False)
    TABLES_DIR.mkdir(exist_ok=True)
    paper_table(t, specs).to_csv(TABLES_DIR / "policy_cost.csv", index=False)
    print(f"Saved {OUT_DIR / 'policy_cost_runs.csv'}, {TABLES_DIR / 'policy_cost.csv'}")


if __name__ == "__main__":
    main()
