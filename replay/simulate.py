# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Day-by-day repair replay over the CE logs.

Each day: fold in the day's errors, recompute every server's fault scope, ask the policy
for an action and charge it.  Escalation refunds retired pages; a DIMM swap overtaken by
a server outage moves to `dimm_superseded`.  A server stops counting at its first DUE.

    python simulate.py --policy 2 --tag p2
    python simulate.py --emit-snapshots --tag snapall
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# features first: it caps dask's threads
from features import FEATURE_COLS, KEY_COLS, features_for_day  # noqa: E402
from policy import (  # noqa: E402
    ACTION_RANK, DIMM, DIMM_ACTIONS, DIMM_PAGECAP, LOC_KEYS, NONE, PAGE, POLICY_CE_RATE,
    POLICY_CE_RATE_PREDICTED, POLICY_DIMM_SCOPED, POLICY_PREDICTED, POLICY_SCOPED,
    Policy, SERVER, classify_scope, decide, decide_ce_rate, decide_dimm_scoped, gate,
)

PROCESS_CE = HERE.parent / "process_ce"
sys.path.insert(0, str(PROCESS_CE))
from load import load_day  # noqa: E402
from schema import CLASSIFY_COLUMNS, is_cpu_platform_server_out, list_days  # noqa: E402
from process_uce.schema import DUE_MONTHS  # noqa: E402

OUT_DIR = HERE / "output"
DATA_DIR = PROCESS_CE / "data" / "DDR4"
UCE_CSV = HERE.parent / "process_uce" / "results" / "DDR4_uce.csv"
SNAPSHOT_COLS = KEY_COLS + FEATURE_COLS

DIMM_SUPERSEDED = "dimm_superseded"
SWAP_BANDS = [DIMM, DIMM_PAGECAP]
SUPERSEDED_BANDS = [DIMM_SUPERSEDED]
BANDS = SWAP_BANDS + SUPERSEDED_BANDS


class ServerState:
    """One server's active fault record (replaced DIMMs excluded)."""
    __slots__ = ("cpu_platform_server_out", "action", "locs", "pages_seen",
                 "retired", "today_by_dimm", "swapped_dimms",
                 "open_dimm", "rows", "row_days", "same_bank_row")

    def __init__(self, cpu_platform_server_out=False):
        self.cpu_platform_server_out = cpu_platform_server_out
        self.action = NONE
        self.locs = set()            # (memory_id, rank_id, device_id)
        self.pages_seen = {}         # page -> loc
        self.retired = {}            # page -> loc, offlined now
        self.today_by_dimm = {}      # memory_id -> today's errors
        self.swapped_dimms = set()
        self.open_dimm = None        # (memory_id, band)
        self.rows = []               # daily frames, for the features
        self.row_days = []
        self.same_bank_row = False


def load_due_dates(path=UCE_CSV, months=DUE_MONTHS):
    """server_id -> day of its first DUE."""
    u = pd.read_csv(path, low_memory=False,
                    usecols=["server_id", "uce_date", "first_uce_mon"])
    u = u[u["first_uce_mon"].isin(list(months))]
    return (u.assign(t=pd.to_datetime(u["uce_date"]).dt.normalize())
             .groupby("server_id")["t"].min())


class Tally:
    """Fleet totals and the action log."""
    def __init__(self):
        self.pages = 0
        self.charged = {b: 0 for b in BANDS}
        self.offline = set()
        self.actions = []
        self.daily = []

    def act(self, date, server_id, action, memoryids, d_band):
        self.actions.append(dict(date=date, server_id=server_id, action=action,
                                 memoryids=memoryids,
                                 **{f"d_{b}": d_band.get(b, 0) for b in SWAP_BANDS}))

    def log_day(self, date):
        self.daily.append(dict(
            date=date, pages_retired_cum=self.pages,
            dimms_replaced_cum=sum(self.charged[b] for b in SWAP_BANDS),
            dimms_superseded_cum=sum(self.charged[b] for b in SUPERSEDED_BANDS),
            servers_out_of_service_cum=len(self.offline),
        ))

    def print_day(self, date, used, touched, t0):
        print(f"{date}  rows={used:>8,}  touched={len(touched):>6,}  "
              f"pages={self.pages:>9,}  "
              f"swapped={sum(self.charged[b] for b in SWAP_BANDS):>6,}  "
              f"offline={len(self.offline):>5,}  [{time.time() - t0:5.1f}s]", flush=True)


def _append_csv(path, frame):
    new = not path.exists()
    frame.to_csv(path, mode="w" if new else "a", header=new, index=False)


def _same_bank_row(g):
    """Two devices at one (memory_id, rank_id, bank, row) today."""
    cells = {}
    for m, rk, bk, rw, dv in zip(g["memory_id"], g["rank_id"], g["bank"],
                                 g["row"], g["device_id"]):
        devs = cells.setdefault((m, rk, bk, rw), set())
        devs.add(dv)
        if len(devs) > 1:
            return True
    return False


def _ingest(st, g, date, keep_cols):
    """Fold one server's errors of `date` into its record; the rows used."""
    if st.swapped_dimms:
        g = g[~g["memory_id"].isin(st.swapped_dimms)]
        if g.empty:
            return 0
    st.locs.update(zip(g["memory_id"], g["rank_id"], g["device_id"]))
    if not st.same_bank_row:
        st.same_bank_row = _same_bank_row(g)
    for page, mem, rank, dev in zip(g["page_number"], g["memory_id"], g["rank_id"],
                                    g["device_id"]):
        st.pages_seen.setdefault(page, (mem, rank, dev))
    st.today_by_dimm = {m: int(c) for m, c
                        in g.groupby("memory_id")["err_cnt_per_day"].sum().items()}
    st.rows.append(g[keep_cols])
    st.row_days.append(pd.Timestamp(date))
    return len(g)


def _history(state, touched, date, feature_window):
    """The touched servers' rows, the last `feature_window` days only if set."""
    if feature_window:
        cutoff = pd.Timestamp(date) - pd.Timedelta(days=feature_window - 1)
        frames = [f for s in touched
                  for f, fd in zip(state[s].rows, state[s].row_days) if fd >= cutoff]
    else:
        frames = [f for s in touched for f in state[s].rows]
    return pd.concat(frames, ignore_index=True)


def _act_dimm_scoped(date, state, touched, policy, tally):
    """Policy 4: each DIMM on its own; no server outages."""
    for server_id in touched:
        st = state[server_id]
        for mem in sorted({m for m, _, _ in st.locs} - st.swapped_dimms):
            devs = {(r, d) for m, r, d in st.locs if m == mem}
            pages_m = {pg for pg, l in st.pages_seen.items() if l[0] == mem}
            want = decide_dimm_scoped(len(devs), len(pages_m),
                                      st.today_by_dimm.get(mem, 0), policy)
            if want == NONE:
                continue
            band = None
            if want == PAGE:
                fresh = {pg: st.pages_seen[pg] for pg in pages_m if pg not in st.retired}
                if not fresh:
                    continue
                st.retired.update(fresh)
                d_pages = len(fresh)
            else:
                mine = [pg for pg, l in st.retired.items() if l[0] == mem]
                for pg in mine:
                    del st.retired[pg]
                d_pages = -len(mine)
                band = want
                tally.charged[band] += 1
                st.swapped_dimms.add(mem)
                st.locs = {l for l in st.locs if l[0] != mem}
            tally.pages += d_pages
            tally.act(date, server_id, want, str(mem), {band: 1} if band else {})


def _act_ce_rate(date, state, touched, policy, p_due, tally):
    """Policies 2 and 5: swap each DIMM over the daily CE bar."""
    for server_id in touched:
        st = state[server_id]
        for mem in sorted({m for m, _, _ in st.locs} - st.swapped_dimms):
            if decide_ce_rate(st.today_by_dimm.get(mem, 0), policy) == NONE:
                continue
            if (policy.kind == POLICY_CE_RATE_PREDICTED
                    and gate(DIMM, p_due.get((server_id, mem), 0.0), policy) == NONE):
                continue
            st.swapped_dimms.add(mem)
            tally.charged[DIMM] += 1
            st.locs = {l for l in st.locs if l[0] != mem}
            tally.act(date, server_id, DIMM, str(mem), {DIMM: 1})


def _act_scoped(date, state, touched, policy, p_due, tally):
    """Policies 1 and 3: the action the server's fault scope calls for, escalating."""
    loc = pd.DataFrame([(s, m, r, d) for s in touched for (m, r, d) in state[s].locs],
                       columns=LOC_KEYS)
    scope = classify_scope(loc)
    for server_id in touched:
        st = state[server_id]
        dimms = {m for m, _, _ in st.locs}
        n_today = max((st.today_by_dimm.get(m, 0) for m in dimms), default=0)
        want = decide(scope[server_id], len(st.pages_seen), n_today, policy,
                      cpu_platform_server_out=st.cpu_platform_server_out,
                      same_bank_row=st.same_bank_row)
        if want != NONE and policy.kind == POLICY_PREDICTED:
            p = max((p_due.get((server_id, m), 0.0) for m in dimms), default=0.0)
            want = gate(want, p, policy)
        if want == NONE:
            continue

        d_pages, d_band, out = 0, {b: 0 for b in BANDS}, False
        if ACTION_RANK[want] > ACTION_RANK[st.action]:
            # escalation: refund pages; an open swap moves to superseded
            d_pages -= len(st.retired)
            st.retired.clear()
            if st.open_dimm is not None and want not in DIMM_ACTIONS:
                d_band[st.open_dimm[1]] -= 1
                d_band[DIMM_SUPERSEDED] += 1
                st.open_dimm = None
            st.action = want
            if want in DIMM_ACTIONS:
                st.open_dimm = (next(iter(dimms)), want)
                d_band[want] += 1
            elif want == SERVER:
                out = True
                tally.offline.add(server_id)

        if want == PAGE and st.action == PAGE:
            new = st.pages_seen.keys() - st.retired.keys()
            for pg in new:
                st.retired[pg] = st.pages_seen[pg]
            d_pages += len(new)

        tally.pages += d_pages
        for b, v in d_band.items():
            tally.charged[b] += v
        if d_pages or any(d_band.values()) or out:
            tally.act(date, server_id, want, "|".join(str(m) for m in sorted(dimms)), d_band)


def simulate(days, files_by_day, keep_servers, policy, due_dates,
             snapshot_path=None, predictor=None, feature_window=None, history=None):
    """(daily, actions, servers) frames.  `history` collects the predictor's input size."""
    state, tally = {}, Tally()
    due = pd.Series(due_dates)
    censored = set()
    need_features = snapshot_path is not None or predictor is not None

    for date in days:
        t0 = time.time()
        if len(due):
            censored = set(due.index[due <= pd.Timestamp(date)])
        day = load_day(files_by_day[date])
        if keep_servers is not None:
            day = day[day["server_id"].isin(keep_servers)]
        day = day[~day["server_id"].isin(tally.offline) & ~day["server_id"].isin(censored)]

        keep_cols = [c for c in CLASSIFY_COLUMNS if c in day.columns]
        touched, used = [], 0
        for server_id, g in day.groupby("server_id", sort=False):
            st = state.get(server_id)
            if st is None:
                st = state[server_id] = ServerState(is_cpu_platform_server_out(g))
            n = _ingest(st, g, date, keep_cols)
            if n:
                touched.append(server_id)
                used += n

        p_due = {}
        if need_features:
            hist = _history(state, touched, date, feature_window)
            feats = features_for_day(hist, date)
            if snapshot_path is not None and len(feats):
                _append_csv(snapshot_path, feats[SNAPSHOT_COLS])
            if predictor is not None and len(feats):
                p_due = dict(zip(zip(feats["server_id"], feats["memory_id"]),
                                 predictor.score(feats)))
            if history is not None:
                history.append(dict(date=date, hist_rows=len(hist), dimm_rows=len(feats)))

        if policy.kind == POLICY_DIMM_SCOPED:
            _act_dimm_scoped(date, state, touched, policy, tally)
        elif policy.kind in (POLICY_CE_RATE, POLICY_CE_RATE_PREDICTED):
            _act_ce_rate(date, state, touched, policy, p_due, tally)
        else:
            _act_scoped(date, state, touched, policy, p_due, tally)
        tally.log_day(date)
        tally.print_day(date, used, touched, t0)

    servers = pd.DataFrame({"server_id": list(state)})
    return pd.DataFrame(tally.daily), pd.DataFrame(tally.actions), servers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="", help="output file suffix")
    p.add_argument("--emit-snapshots", action="store_true",
                   help="write sim_snapshots<tag>.csv, the predictor's training set")
    p.add_argument("--feature-window", type=int, default=None, metavar="W",
                   help="predictor features from the last W days only")
    p.add_argument("--keep-servers", default=None,
                   help="file of server ids to restrict the run to")
    d = Policy()
    p.add_argument("--policy", choices=("1", "2", "3", "4", "5"), default="1",
                   help="1 scope ladder; 2 daily CE bar; 3 = 1 + predictor; "
                        "4 = 1 without server outages; 5 = 2 + predictor")
    p.add_argument("--dimm-swap-min-errors", type=int, default=d.dimm_swap_min_errors,
                   help=f"daily errors that swap a DIMM (default: {d.dimm_swap_min_errors})")
    p.add_argument("--server-out-all-cpus", action="store_true",
                   help="drop the same-bank+row requirement on every cpu platform")
    p.add_argument("--model", default=None, help="policies 3 and 5: the trained model")
    p.add_argument("--due-prob-min", type=float, default=d.due_prob_min,
                   help=f"policies 3 and 5: predictor threshold (default: {d.due_prob_min})")
    return p.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    kind = {"1": POLICY_SCOPED, "2": POLICY_CE_RATE, "3": POLICY_PREDICTED,
            "4": POLICY_DIMM_SCOPED, "5": POLICY_CE_RATE_PREDICTED}[args.policy]
    policy = Policy(kind=kind,
                    dimm_swap_min_errors=args.dimm_swap_min_errors,
                    due_prob_min=args.due_prob_min,
                    server_out_needs_same_bank_row=not args.server_out_all_cpus)

    files_by_day = list_days(DATA_DIR)
    days = list(files_by_day)
    keep = None
    if args.keep_servers:
        keep = {l.strip() for l in Path(args.keep_servers).read_text().split() if l.strip()}
    print(f"simulating {len(days)} days ({days[0]} .. {days[-1]})"
          + (f", {len(keep):,} servers" if keep else ""))
    print(f"{policy}\n")

    predictor = None
    if policy.kind in (POLICY_PREDICTED, POLICY_CE_RATE_PREDICTED):
        from predictor import DuePredictor
        predictor = DuePredictor(args.model)
        print(f"predictor: {predictor.path.name}\n")

    tag = f"_{args.tag}" if args.tag else ""
    snap_path = None
    if args.emit_snapshots:
        snap_path = OUT_DIR / f"sim_snapshots{tag}.csv"
        snap_path.unlink(missing_ok=True)

    history = []
    daily, actions, servers = simulate(days, files_by_day, keep, policy, load_due_dates(),
                                       snapshot_path=snap_path, predictor=predictor,
                                       feature_window=args.feature_window, history=history)

    for name, frame in (("daily", daily), ("actions", actions), ("servers", servers)):
        out = OUT_DIR / f"sim_{name}{tag}.csv"
        frame.to_csv(out, index=False)
        print(f"Saved {out}  ({len(frame):,} rows)")
    if history:
        pd.DataFrame(history).to_csv(OUT_DIR / f"history{tag}.csv", index=False)


if __name__ == "__main__":
    main()
