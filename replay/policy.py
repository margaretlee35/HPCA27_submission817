# Copyright (c) 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Fault scope and each policy's repair decision.

Scope of a server's active fault locations:

    multi_dimm         >1 DIMM
    lane               one DIMM, >1 rank, every rank with the same device set
    other_single_dimm  one DIMM, otherwise >1 device
    single_device      one device

Policy 1 (scoped):

    multi_dimm         server out, if allowed (server_out_allowed), else none
    lane               dimm if today's errors >= dimm_swap_min_errors, else none
    other_single_dimm  same
    single_device      page while pages <= page_retire_budget, else dimm_pagecap

Policy 2 (ce_rate): swap any DIMM with today's errors >= dimm_swap_min_errors.
Policy 3 / 5: policy 1 / 2 with the predictor vetoing actions (gate).
Policy 4 (dimm_scoped): policy 1 per DIMM, without server outages.
"""
from dataclasses import dataclass

import pandas as pd

MULTI_DIMM = "multi_dimm"
LANE = "lane"
OTHER_SINGLE_DIMM = "other_single_dimm"
SINGLE_DEVICE = "single_device"

LOC_KEYS = ["server_id", "memory_id", "rank_id", "device_id"]

NONE = "none"
PAGE = "page"
DIMM = "dimm"
DIMM_PAGECAP = "dimm_pagecap"    # a single-device fault over the page budget
SERVER = "server"
ACTION_RANK = {NONE: 0, PAGE: 1, DIMM: 2, DIMM_PAGECAP: 2, SERVER: 3}
DIMM_ACTIONS = (DIMM, DIMM_PAGECAP)

POLICY_SCOPED = "scoped"                         # 1
POLICY_CE_RATE = "ce_rate"                       # 2
POLICY_PREDICTED = "predicted"                   # 3
POLICY_DIMM_SCOPED = "dimm_scoped"               # 4
POLICY_CE_RATE_PREDICTED = "ce_rate_predicted"   # 5


@dataclass(frozen=True)
class Policy:
    kind: str = POLICY_SCOPED
    dimm_swap_min_errors: int = 10
    page_retire_budget: int = 16
    due_prob_min: float = 0.5
    server_out_needs_same_bank_row: bool = True


def classify_scope(loc):
    """server_id -> scope, from the distinct LOC_KEYS rows."""
    if len(loc) == 0:
        return pd.Series(dtype=object, name="scope")
    d = loc.drop_duplicates(LOC_KEYS)

    ndimm = d.groupby("server_id")["memory_id"].nunique()
    out = pd.Series(SINGLE_DEVICE, index=ndimm.index, dtype=object)
    out[ndimm.index[ndimm > 1]] = MULTI_DIMM
    rest = d[d["server_id"].isin(ndimm.index[ndimm == 1])]

    nrank = rest.groupby("server_id")["rank_id"].nunique()
    multi = nrank.index[nrank > 1]
    if len(multi):
        mr = rest[rest["server_id"].isin(multi)]
        dev_by_rank = mr.groupby(["server_id", "rank_id"])["device_id"].apply(frozenset)
        same = dev_by_rank.groupby("server_id").nunique() == 1
        out[same.index[same]] = LANE
        out[same.index[~same]] = OTHER_SINGLE_DIMM

    sr = rest[~rest["server_id"].isin(multi)]
    ndev = sr.groupby("server_id")["device_id"].nunique()
    out[ndev.index[ndev > 1]] = OTHER_SINGLE_DIMM
    return out.rename("scope")


def decide_ce_rate(errors_today, policy):
    """Policy 2."""
    return DIMM if errors_today >= policy.dimm_swap_min_errors else NONE


def _pages(n_pages, policy):
    return PAGE if n_pages <= policy.page_retire_budget else DIMM_PAGECAP


def server_out_allowed(cpu_platform_server_out, same_bank_row, policy):
    """Always on the server-out cpu platform; elsewhere only with same_bank_row."""
    return bool(cpu_platform_server_out or same_bank_row
                or not policy.server_out_needs_same_bank_row)


def decide(scope, n_pages, errors_today, policy, cpu_platform_server_out=False,
           same_bank_row=False):
    """Policy 1."""
    if scope == MULTI_DIMM:
        return (SERVER if server_out_allowed(cpu_platform_server_out, same_bank_row, policy)
                else NONE)
    if scope in (LANE, OTHER_SINGLE_DIMM):
        return decide_ce_rate(errors_today, policy)
    if scope == SINGLE_DEVICE:
        return _pages(n_pages, policy)
    raise ValueError(f"unknown scope {scope!r}")


def decide_dimm_scoped(n_devices, n_pages, errors_today, policy):
    """Policy 4, one DIMM: n_devices counts (rank_id, device_id) pairs on it."""
    if n_devices <= 1:
        return _pages(n_pages, policy)
    return decide_ce_rate(errors_today, policy)


def gate(want, p_due, policy):
    """Policies 3 and 5: drop the action when p_due < due_prob_min."""
    return NONE if p_due < policy.due_prob_min else want
