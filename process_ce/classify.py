# Copyright (c) 2023, 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Raw errors -> one classified row per faulty DRAM device (server_id, memory_id,
rank_id, device_id).  Used by run.py and by the replay.

    classify_fault_by_device                                the entry point: the three stages below, in order
    stage 1  logical          classify_logical_fault_mode   group rows per device,
                                                            logical_fmode
    stage 2  physical         classify_physical_fault_mode  physical_fmode
    stage 3  temporal         classify_temporal_fault_type  day / error counts, temporal_ftype

"""
from collections import defaultdict
from typing import List

import numpy as np
import pandas as pd

from utils import (
    flatten_value,
    groupby_agg,
    mask_span,
    mask_unique,
    safe_max,
    safe_min,
    split_on_mask,
)

# --- DRAM microarchitecture configs, in rows (used by the stage-2 rules) ---------------------------------
# MAX_SUBARRAY_HEIGHT follows Nam et al., "DRAMScope: Uncovering DRAM Microarchitecture
# and Characteristics by Issuing Memory Commands", ISCA '24,
# https://doi.org/10.1109/ISCA59077.2024.00083
MAX_SUBARRAY_HEIGHT = 832
SUBBANK_HEIGHT_32K = 32 * 2**10
SUBBANK_HEIGHT_16K = 16 * 2**10
COUPLED_ROW_DISTANCE = 64 * 2**10


# columns of `df` that classify.py reads; any other column is carried through
REQUIRED_COLUMNS = ['server_id', 'memory_id', 'rank_id', 'device_id', 'bank', 'row',
                    'col', 'error_date', 'err_cnt_per_day']


def classify_fault_by_device(df, observation_end=None):
    """`df` (schema.apply_schema rows) classified per device.

    observation_end   last day of the observation window; default: the last error date
                      in `df`.  The replay passes "today".
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    assert not missing, f"classify_fault_by_device: df is missing columns {missing}"
    faults = classify_logical_fault_mode(df)
    faults = classify_physical_fault_mode(faults)
    faults = classify_temporal_fault_type(faults, observation_end)
    return faults


# ======================================================================================
# Stage 1 -- logical fault mode
# ======================================================================================
# Group raw errors per faulty device and assign each a logical_fmode.
#

def mask_uncorrelated_multiple_sbits(x, num_bit):
    """True if the device has <= num_bit locations and no two share a row or a column
    in the same bank."""
    pairs = set(zip(x['row'], x['col'], x['bank']))
    if len(pairs) > num_bit:
        return False

    bank_to_rows = {}
    bank_to_cols = {}
    for r, c, b in pairs:
        if b not in bank_to_rows:
            bank_to_rows[b] = set()
            bank_to_cols[b] = set()
        if r in bank_to_rows[b] or c in bank_to_cols[b]:
            return False
        bank_to_rows[b].add(r)
        bank_to_cols[b].add(c)
    return True


def extract_bit_pattern(fv):
    """bit_pattern: each error's bit-level pattern -- sbit, dq0/1/2/3 or mbit."""
    return fv


def classify_logical_fault_mode(df_orig):

    group_keys = ['server_id', 'memory_id', 'rank_id', 'device_id']
    df = df_orig.reset_index(drop=True)

    # per (bank, row, col) location, then per device
    fv = groupby_agg(df, group_keys + ['bank', 'row', 'col'])
    fv = groupby_agg(fv, group_keys)

    # error locations per device and bit-level error pattern: predictor features, also
    # used by the splits below
    fv['loc_cnt'] = fv['row'].apply(len)
    fv = extract_bit_pattern(fv)

    all_sbit = fv['bit_pattern'].swifter.apply(lambda x: all(e == 'sbit' for e in x))
    single_bit = fv[fv.swifter.apply(lambda x: mask_uncorrelated_multiple_sbits(x, num_bit=2), axis=1) & all_sbit]

    single_word = fv[(fv['loc_cnt'] <= 1) & (~fv.index.isin(single_bit.index))]

    # The old reference repo's multi_socket / multi_rank split is not followed and was
    # removed from this code.
    fv = fv[~fv.index.isin(single_bit.index) & ~fv.index.isin(single_word.index)]

    single_bank = fv[fv['bank'].swifter.apply(lambda x: len(set(x)))==1]
    multi_bank = fv[~fv.index.isin(single_bank.index)]

    single_column = single_bank[single_bank['col'].swifter.apply(lambda x: len(set(x)))==1]
    single_bank = single_bank[~single_bank.index.isin(single_column.index)]

    single_row = single_bank[single_bank['row'].swifter.apply(lambda x: len(set(x)))==1]
    single_bank = single_bank[~single_bank.index.isin(single_row.index)]

    logical_frames = {
        'multi_bank': multi_bank,
        'single_bank': single_bank,
        'single_row': single_row,
        'single_column': single_column,
        'single_bit': single_bit,
        'single_word': single_word,
    }
    frames = [frame.assign(logical_fmode=fmode)
              for fmode, frame in logical_frames.items() if not frame.empty]
    if not frames:
        return fv.iloc[0:0].assign(logical_fmode=pd.Series(dtype='object'))
    return pd.concat(frames, ignore_index=True)


# ======================================================================================
# Stage 2 -- physical fault mode
# ======================================================================================
# Split each logical_fmode into the DRAM component most likely to have failed
# (physical_fmode).
#
#     single_bit, single_word        passed through unchanged
#     single_row      -> _classify_single_row      wordline / SWD / MWL faults
#     single_column   -> _classify_single_column   bitline / sense amp / column decoder / CSL
#     single_bank     -> _classify_single_bank     row decoder, MWL, LWL select, then column
#                                                  decoder / CSL / 2x2 mat on what is left
#     multi_bank      -> _classify_multi_bank      bank control / potential sense amp / CSL
#


def _min_locs_per_row(rc_pairs):
    """Given a fault's list of (row, col) locations, return the number of distinct
    columns in its sparsest row (== 1 means one row holds a single-bit location)."""
    per_row = defaultdict(set)
    for r, c in rc_pairs:
        per_row[r].add(c)
    return min((len(cols) for cols in per_row.values()), default=0)


def classify_physical_fault_mode(fv):
    """`fv` (stage 1's output) with a physical_fmode column, every device kept."""
    def by_logical_fmode(fmode):
        return fv[fv['logical_fmode'] == fmode].copy()

    physical_frames = {
        'single_bit': by_logical_fmode('single_bit'),
        'single_word': by_logical_fmode('single_word'),
        **_classify_single_row(by_logical_fmode('single_row')),
        **_classify_single_column(by_logical_fmode('single_column')),
        **_classify_single_bank(by_logical_fmode('single_bank')),
        **_classify_multi_bank(by_logical_fmode('multi_bank')),
    }

    frames = [frame.assign(physical_fmode=fmode)
              for fmode, frame in physical_frames.items() if not frame.empty]
    if not frames:
        return fv.iloc[0:0].assign(physical_fmode=pd.Series(dtype='object'))
    return pd.concat(frames, ignore_index=True)


def _classify_single_row(single_row):
    # fault               footprint            errors                    label
    # local wordline      1 row / 1 mat        1 DQ (or sbit), no mbit   local_wordline
    # SWD, subarray edge  1 row / 1 mat        1 DQ (= local wordline)   local_wordline
    # SWD, mid-subarray   1 row / 2 mats       2 DQs (1 DQ if shared)    swd_srow_2dq
    # MWL / row decoder   1 row / 4 or 8 mats  the rest                  mwl_srow

    is_local_wordline = single_row['bit_pattern'].swifter.apply(lambda x: all(e == 'sbit' for e in x))
    is_local_wordline |= single_row['bit_pattern'].swifter.apply(lambda x: len(set([e for e in x if e.startswith('dq')])) == 1 if 'bit_pattern' in single_row.columns else pd.Series(False, index=single_row.index))
    is_local_wordline &= single_row['bit_pattern'].swifter.apply(lambda x: 'mbit' not in x) if 'bit_pattern' in single_row.columns else pd.Series(False, index=single_row.index)
    local_wordline, single_row = split_on_mask(single_row, is_local_wordline)

    is_swd_srow_2dq = single_row['bit_pattern'].swifter.apply(lambda x: len(set([e for e in x if e.startswith('dq')])) == 2 if 'bit_pattern' in single_row.columns else pd.Series(False, index=single_row.index))
    swd_srow_2dq, mwl_srow = split_on_mask(single_row, is_swd_srow_2dq)

    return {
        'local_wordline': local_wordline,
        'swd_srow_2dq': swd_srow_2dq,
        'mwl_srow': mwl_srow,
    }


def _classify_single_column(single_column):
    # local bitline: 1 col / 1 mat, row span <= subarray height
    # label: local_bitline
    is_local_bitline = mask_span(single_column, 'row', max_span=MAX_SUBARRAY_HEIGHT)
    local_bitline, not_clustered_single_column = split_on_mask(single_column, is_local_bitline)

    # sense amp, mid-subbank: 1 col / 2 adjacent mats, row span <= 2 subarray heights
    # label: single_sense_amp
    is_sense_amp_single_cluster = mask_span(not_clustered_single_column, 'row', max_span=MAX_SUBARRAY_HEIGHT*2)
    sense_amp_single_cluster, not_clustered_single_column = split_on_mask(not_clustered_single_column, is_sense_amp_single_cluster)

    # sense amp, subbank edge: 2 row clusters within a 32K subbank, upper cluster
    # span <= subarray height
    # label: single_sense_amp
    is_sense_amp_two_cluster = mask_span(not_clustered_single_column, 'row', max_span=SUBBANK_HEIGHT_32K)
    upper_cluster_rows = not_clustered_single_column['row'].swifter.apply(lambda x: np.array(x)[np.array(x) > min(x) + MAX_SUBARRAY_HEIGHT])
    is_sense_amp_two_cluster &= (upper_cluster_rows.swifter.apply(lambda x: max(x)-min(x) if len(x)>0 else 0) <= MAX_SUBARRAY_HEIGHT)
    sense_amp_two_cluster, not_clustered_single_column = split_on_mask(not_clustered_single_column, is_sense_amp_two_cluster)

    # column decoder misdecode: 1 col / 2 row clusters 64K apart (+- subarray height)
    # label: decoder_single_col
    is_decoder_single_col = mask_span(not_clustered_single_column, 'row', min_span=COUPLED_ROW_DISTANCE-MAX_SUBARRAY_HEIGHT)
    is_decoder_single_col &= mask_span(not_clustered_single_column, 'row', max_span=COUPLED_ROW_DISTANCE+MAX_SUBARRAY_HEIGHT)
    decoder_single_col, not_clustered_single_column = split_on_mask(not_clustered_single_column, is_decoder_single_col)

    # CSL, subbank level: 1 col / 1 subbank, row span <= 32K
    # label: single_csl_column (a subarray-level CSL looks like local_bitline; a
    # bank-level CSL stays in not_clustered_single_column)
    is_csl_subbank_level = mask_span(not_clustered_single_column,'row', max_span=SUBBANK_HEIGHT_32K)
    csl_subbank_level, not_clustered_single_column = split_on_mask(not_clustered_single_column, is_csl_subbank_level)

    return {
        'local_bitline': local_bitline,
        'single_sense_amp': pd.concat([sense_amp_single_cluster, sense_amp_two_cluster], ignore_index=True),
        'decoder_single_col': decoder_single_col,
        'single_csl_column': csl_subbank_level,
        'not_clustered_single_column': not_clustered_single_column,
    }


def _classify_single_bank(single_bank):
    # row-major rules

    # two rows 64K apart (half page): exactly 2 rows, > 2 columns, row span = 64K
    #   SWD between two logical subarrays: all sbit or <= 2 DQs, no mbit
    #   label: swd_trow_64k_delta
    #   MWL across a physical subarray: the rest
    #   label: mwl_trow_64k_delta
    try:
        is_two_row_64k_delta = mask_unique(single_bank, 'row', eq_count=2)
        is_two_row_64k_delta &= mask_unique(single_bank, 'col', min_gt_count=2)
        is_two_row_64k_delta &= mask_span(single_bank, 'row', eq_span=COUPLED_ROW_DISTANCE)
        two_row_64k_delta, single_bank = split_on_mask(single_bank, is_two_row_64k_delta)

        is_swd_trow_64k_delta = two_row_64k_delta['bit_pattern'].swifter.apply(lambda x: all(e == 'sbit' for e in x))
        is_swd_trow_64k_delta |= two_row_64k_delta['bit_pattern'].swifter.apply(lambda x: len(set([e for e in x if e.startswith('dq')])) <= 2) if 'bit_pattern' in two_row_64k_delta.columns else pd.Series(False, index=two_row_64k_delta.index)
        is_swd_trow_64k_delta &= two_row_64k_delta['bit_pattern'].swifter.apply(lambda x: 'mbit' not in x) if 'bit_pattern' in two_row_64k_delta.columns else pd.Series(False, index=two_row_64k_delta.index)

        swd_trow_64k_delta, mwl_trow_64k_delta = split_on_mask(two_row_64k_delta, is_swd_trow_64k_delta)
    except:
        swd_trow_64k_delta = pd.DataFrame()
        mwl_trow_64k_delta = pd.DataFrame()

    # The next three rules and single_bank_2x2mat follow Chung et al., "DRAM Fault
    # Classification through Large-Scale Field Monitoring for Robust Memory RAS
    # Management", MICRO '25, https://doi.org/10.1145/3725843.3756089

    # MWL, 4 consecutive even or odd rows: row span <= 6, > 2 columns, all rows the same
    # parity
    # label: mwl_4consec
    try:
        is_mwl_4consec = mask_span(single_bank, 'row', max_span=6)
        is_mwl_4consec &= mask_unique(single_bank, 'col', min_gt_count=2)
        is_mwl_4consec &= single_bank['row'].swifter.apply(lambda x: all(r % 2 == 0 for r in x) or all(r % 2 == 1 for r in x))
        mwl_4consec, single_bank = split_on_mask(single_bank, is_mwl_4consec)
    except:
        mwl_4consec = pd.DataFrame()

    # EAWLb: rows k and k+8: exactly 2 rows, row span = 8, > 2 columns
    # label: rdec_eawl
    try:
        is_rdec_eawl = mask_span(single_bank, 'row', eq_span=8)
        is_rdec_eawl &= mask_unique(single_bank, 'col', min_gt_count=2)
        is_rdec_eawl &= mask_unique(single_bank, 'row', eq_count=2)
        rdec_eawl, single_bank = split_on_mask(single_bank, is_rdec_eawl)
    except:
        rdec_eawl = pd.DataFrame()

    # EEWLb: rows a multiple of 8 apart within two adjacent subarrays: row span <= 2
    # subarray heights, > 1 row, > 2 columns, some two rows 8k apart
    # label: rdec_eewl
    try:
        is_rdec_eewl = mask_span(single_bank, 'row', max_span=2*MAX_SUBARRAY_HEIGHT)
        is_rdec_eewl &= mask_unique(single_bank, 'col', min_gt_count=2)
        is_rdec_eewl &= mask_unique(single_bank, 'row', min_gt_count=1)
        is_rdec_eewl &= single_bank['row'].swifter.apply(lambda x: any(abs(r1 - r2) % 8 == 0 for i, r1 in enumerate(x) for r2 in x[i+1:]))
        rdec_eewl, single_bank = split_on_mask(single_bank, is_rdec_eewl)
    except:
        rdec_eewl = pd.DataFrame()

    # The row-decoder levels follow Yuksel et al., "Simultaneous Many-Row Activation in
    # Off-the-Shelf DRAM Chips: Experimental Characterization and Analysis", DSN 2024,
    # https://doi.org/10.1109/DSN58291.2024.00024: global decoder (wrong subarray),
    # subarray decoders C/D/E (wrong 8-row cluster), local decoders A/B (within 8 rows).

    # local row decoder A/B: row span <= 7, > 2 columns
    # label: rdec_local_ab_lte8
    # The rest (ncsb, "not clustered single bank") goes on to the rules below.
    try:
        is_rdec_local_ab_lte8 = mask_span(single_bank, 'row', max_span=(8-1))
        is_rdec_local_ab_lte8 &= mask_unique(single_bank, 'col', min_gt_count=2)
        #rdec_local_ab_lte8, single_bank = split_on_mask(single_bank, is_rdec_local_ab_lte8)
        rdec_local_ab_lte8, ncsb = split_on_mask(single_bank, is_rdec_local_ab_lte8)
    except:
        rdec_local_ab_lte8 = pd.DataFrame()

    # subarray row decoder shared by two logical subarrays: > 2 columns, rows in two
    # clusters, the upper one starting >= 64K - 2 subarray heights above the lowest row
    # label: rdec_subarray_two_clusters_64kdelta
    try:
        is_rdec_subarray_two_clusters_64kdelta = mask_unique(ncsb, 'col', min_gt_count=2)
        upper_cluster = ncsb['row'].swifter.apply(lambda x: np.array(x)[np.array(x) >= min(x)+ MAX_SUBARRAY_HEIGHT])
        is_rdec_subarray_two_clusters_64kdelta &= (upper_cluster.swifter.apply(safe_min) - ncsb['row'].swifter.apply(safe_min) >= COUPLED_ROW_DISTANCE - 2*MAX_SUBARRAY_HEIGHT)
        rdec_subarray_two_clusters_64kdelta, ncsb = split_on_mask(ncsb, is_rdec_subarray_two_clusters_64kdelta)
    except:
        rdec_subarray_two_clusters_64kdelta = pd.DataFrame()

    # LWL select (FX), repeating every 1K rows: > 2 rows, > 2 columns, every gap
    # between rows within 64 rows (one MWL) of a multiple of 1K, row span >= 64K
    # label: lwl_sel
    try:
        is_lwl_sel = mask_unique(ncsb, 'row', min_gt_count=2)
        is_lwl_sel &= mask_unique(ncsb, 'col', min_gt_count=2)

        rng = [ i for i in range(0,64)] + [i for i in range(1024-1,1024-1-64,-1)]
        is_lwl_sel &= ncsb['row'].swifter.apply(lambda x: sorted(set(x))).swifter.apply(lambda x: set(np.diff(x)%(2**10))).swifter.apply(lambda x: all([i in [j for j in rng] for i in x]))

        is_lwl_sel &= mask_span(ncsb, 'row', min_span=2**16)
        lwl_sel, ncsb = split_on_mask(ncsb, is_lwl_sel)
    except:
        lwl_sel = pd.DataFrame()

    # LWL select, repeating every 16K rows (subbank / subarray level): as lwl_sel, with
    # gaps within 1K rows of a multiple of 16K
    # label: lwl_sel2
    try:
        is_lwl_sel2 = mask_unique(ncsb, 'row', min_gt_count=2)
        is_lwl_sel2 &= mask_unique(ncsb, 'col', min_gt_count=2)

        rng = [ i for i in range(0,1024)] + [i for i in range(2**14-1,2**14-1-1024,-1)]
        is_lwl_sel2 &= ncsb['row'].swifter.apply(lambda x: sorted(set(x))).swifter.apply(lambda x: set(np.diff(x)%(2**14))).swifter.apply(lambda x: all([i in [j for j in rng] for i in x]))

        is_lwl_sel2 &= mask_span(ncsb, 'row', min_span=2**16)
        lwl_sel2, ncsb = split_on_mask(ncsb, is_lwl_sel2)
    except:
        lwl_sel2 = pd.DataFrame()

    # global row decoder: > 2 columns, rows in two clusters >= 62K apart
    # label: global_row_decoder_two_clusters
    try:
        is_global_row_decoder_two_clusters = mask_unique(ncsb, 'col', min_gt_count=2)
        upper_cluster = ncsb['row'].swifter.apply(lambda x: np.array(x)[np.array(x) >= min(x)+16*1024])
        lower_cluster = ncsb['row'].swifter.apply(lambda x: np.array(x)[np.array(x) < min(x)+16*1024])
        is_global_row_decoder_two_clusters &= ( upper_cluster.swifter.apply(safe_min) - lower_cluster.swifter.apply(safe_max) >= 62*1024 )
        #is_global_row_decoder_two_clusters &= ncsb['row'].swifter.apply(lambda x:min(np.array(x)[np.array(x) >= min(x)+16*1024])-x.swifter.apply(lambda x: np.array(x)[x>0]).swifter.apply(lambda x: x>=62*1024).swifter.apply(all)
        global_row_decoder_two_clusters, ncsb = split_on_mask(ncsb, is_global_row_decoder_two_clusters)
    except:
        global_row_decoder_two_clusters = pd.DataFrame()

    # column-major rules, on what the row-major rules left (ncsb)

    # column decoder misdecode across logical subarrays: exactly 2 columns, upper row
    # cluster starting >= 64K - 2 subarray heights above the lowest row
    # label: decoder_multi_col
    try:
        upper_cluster = ncsb['row'].swifter.apply(lambda x: np.array(x)[np.array(x) >= min(x)+SUBBANK_HEIGHT_16K])
        is_decoder_two_col = (upper_cluster.swifter.apply(safe_min) - ncsb['row'].swifter.apply(safe_min) >= (COUPLED_ROW_DISTANCE - 2*MAX_SUBARRAY_HEIGHT))
        is_decoder_two_col &= mask_unique(ncsb, 'col', eq_count=2)
        decoder_two_col, ncsb = split_on_mask(ncsb, is_decoder_two_col)
    except:
        decoder_two_col = pd.DataFrame()

    # CSL within a 16K subbank: exactly 2 columns, row span <= 16K + 2 subarray heights
    # label: single_csl_16k_subbank
    try:
        is_single_csl_16k_subbank = mask_span(ncsb, 'row', max_span=(SUBBANK_HEIGHT_16K+2*MAX_SUBARRAY_HEIGHT))
        is_single_csl_16k_subbank &= mask_unique(ncsb, 'col', eq_count=2)
        single_csl_16k_subbank, ncsb = split_on_mask(ncsb, is_single_csl_16k_subbank)
    except:
        single_csl_16k_subbank = pd.DataFrame()

    # other rules, on what is left

    # 2x2 mat (Chung et al., MICRO '25): row span <= 2 subarray heights
    # label: single_bank_2x2mat
    try:
        is_single_bank_2x2mat = mask_span(ncsb, 'row', max_span=2*MAX_SUBARRAY_HEIGHT)
        single_bank_2x2mat, ncsb = split_on_mask(ncsb, is_single_bank_2x2mat)
    except:
        single_bank_2x2mat = pd.DataFrame()

    # not clustered, two rows: exactly 2 rows, > 2 columns
    #   one of the two rows has a single location
    #   label: not_clustered_single_bank_srow_sbit
    #   otherwise
    #   label: not_clustered_single_bank_two_row
    # everything left
    # label: not_clustered_single_bank
    try:
        is_ncsb_two_row = mask_unique(ncsb, 'row', eq_count=2)
        is_ncsb_two_row &= mask_unique(ncsb, 'col', min_gt_count=2)
        ncsb_two_row, ncsb = split_on_mask(ncsb, is_ncsb_two_row)
        ncsb_two_row_rc = ncsb_two_row.apply(lambda x: list(zip(x['row'], x['col'])), axis=1)
        is_ncsb_srow_sbit = (ncsb_two_row_rc.swifter.apply(_min_locs_per_row) == 1)
        ncsb_srow_sbit, ncsb_two_row = split_on_mask(ncsb_two_row, is_ncsb_srow_sbit)
    except:
        ncsb_two_row = pd.DataFrame()
        ncsb_srow_sbit = pd.DataFrame()

    return {
        # row-major
        'swd_trow_64k_delta': swd_trow_64k_delta,
        'mwl_trow_64k_delta': mwl_trow_64k_delta,
        'mwl_4consec': mwl_4consec,
        'rdec_eawl': rdec_eawl,
        'rdec_eewl': rdec_eewl,
        'rdec_local_ab_lte8': rdec_local_ab_lte8,
        'rdec_subarray_two_clusters_64kdelta': rdec_subarray_two_clusters_64kdelta,
        'lwl_sel': lwl_sel,
        'lwl_sel2': lwl_sel2,
        'global_row_decoder_two_clusters': global_row_decoder_two_clusters,
        # column-major
        'decoder_multi_col': decoder_two_col,
        'single_csl_16k_subbank': single_csl_16k_subbank,
        # other
        'single_bank_2x2mat': single_bank_2x2mat,
        'not_clustered_single_bank_srow_sbit': ncsb_srow_sbit,
        'not_clustered_single_bank_two_row': ncsb_two_row,
        'not_clustered_single_bank': ncsb,
    }


def _classify_multi_bank(multi_bank):
    # bank-level candidates: <= 2 columns, >= 4 locations
    # the rest
    # label: not_clustered_multi_bank
    try:
        is_bank_control = mask_unique(multi_bank, 'col', max_count=2)
        is_bank_control &= (multi_bank['row'].apply(len) >= 4)
        bank_control, not_clustered_multi_bank = split_on_mask(multi_bank, is_bank_control)
    except:
        bank_control = pd.DataFrame()

    # candidates split by the server's total locations over its candidates (row_num):
    #   <= 2048 locations (at most 2K rows: a sense amplifier)
    #   label: potential_sense_amp
    #   > 2048 locations
    #   label: potential_csl_column
    # label: bank_control keeps the candidates in neither (none: the two cover all)
    try:
        potential_sense_amp = bank_control.copy()
        potential_positions = potential_sense_amp.groupby(['server_id']).agg({'row':lambda x: sum(x.apply(len))})
        potential_positions.rename(columns={'row':'row_num'}, inplace=True)
        potential_sense_amp = potential_sense_amp.reset_index()
        potential_sense_amp = potential_sense_amp.merge(potential_positions, on='server_id', how='left')
        potential_sense_amp = potential_sense_amp.set_index('index')
        potential_csl_column = potential_sense_amp[potential_sense_amp.row_num > 2048]
        potential_sense_amp = potential_sense_amp[potential_sense_amp.row_num <=2048]

        bank_control = bank_control[~bank_control.index.isin(potential_sense_amp.index)]
        bank_control = bank_control[~bank_control.index.isin(potential_csl_column.index)]
    except Exception:
        potential_sense_amp = pd.DataFrame()
        potential_csl_column = pd.DataFrame()

    return {
        'bank_control': bank_control,
        'potential_sense_amp': potential_sense_amp,
        'potential_csl_column': potential_csl_column,
        'not_clustered_multi_bank': not_clustered_multi_bank,
    }


# ======================================================================================
# Stage 3 -- temporal fault type
# ======================================================================================
# The log is aggregated per day: each raw row is one location on one day, and
# err_cnt_per_day is its error count that day.
#
# temporal_ftype follows Beigi et al., "A Systematic Study of DDR4 DRAM Faults in the
# Field", HPCA 2023, https://doi.org/10.1109/HPCA56546.2023.10071066:
#     transient     all errors on one day (single_bit: and exactly one error)
#     permanent     errors on every day from the first one to observation_end
#     intermittent  the rest


def classify_temporal_fault_type(fv, observation_end=None):
    if fv.empty:
        return fv.copy()
    dates = fv['error_date'].apply(flatten_value)
    if observation_end is None:
        observation_end = dates.apply(max).max()

    first_dates = dates.apply(min)
    last_dates = dates.apply(max)
    error_span = last_dates - first_dates

    df = fv.assign(first_error_date=first_dates,
                   last_error_date=last_dates,
                   day_cnt=dates.apply(lambda x: len(set(x))).fillna(0).astype('uint16'),
                   day_span=(error_span.dt.days + 1).fillna(0).astype('uint16'))

    is_single_day = error_span < pd.Timedelta('24h')
    is_single_count = df['err_cnt_per_day'].apply(_sum_numeric) == 1
    is_transient = is_single_day & ((df['logical_fmode'] != 'single_bit') | is_single_count)
    is_permanent = ~is_transient & (((observation_end - first_dates).dt.days + 1) == df['day_cnt'])
    df = df.assign(temporal_ftype=np.where(is_transient, 'transient',
                                           np.where(is_permanent, 'permanent',
                                                    'intermittent')))

    # predictor features (with day_cnt and day_span above)
    df = df.assign(err_cnt_total=df.swifter.apply(sum_max_cnt_per_day, axis=1))
    df = df.assign(max_err_cnt_per_day=df.swifter.apply(get_max_cnt_per_day, axis=1))
    df = df.assign(
        day_cnt_over_span=np.where(df['day_span'] > 0, df['day_cnt'] / df['day_span'], 0.0),
        avg_err_cnt_per_day=np.where(df['day_cnt'] > 0, df['err_cnt_total'] / df['day_cnt'], 0.0),
        err_cnt_last_day=df.swifter.apply(
            lambda row: _err_cnt_sum_on_last_date(row, last_dates.loc[row.name]), axis=1),
    )
    return df.reset_index(drop=True)


# stage-3 helpers

def _sum_numeric(value):
    total = 0
    for item in flatten_value(value):
        if pd.isna(item):
            continue
        total += item
    return total


def _err_cnt_sum_on_last_date(row, last_date):
    if pd.isna(last_date):
        return pd.NA
    total_on_last_date = 0
    normalized_last_date = pd.to_datetime(last_date)
    for day, cnt in zip(flatten_value(row['error_date']), flatten_value(row['err_cnt_per_day'])):
        if pd.isna(day) or pd.isna(cnt):
            continue
        day = pd.to_datetime(day)
        if day == normalized_last_date:
            total_on_last_date += cnt
    return total_on_last_date


def _build_max_cnt_per_day(df_row):
    """{day: max error count over the device's locations that day}"""
    max_cnt_per_day = {}
    for day, cnt in zip(flatten_value(df_row['error_date']), flatten_value(df_row['err_cnt_per_day'])):
        if day not in max_cnt_per_day or cnt > max_cnt_per_day[day]:
            max_cnt_per_day[day] = cnt
    return max_cnt_per_day


def sum_max_cnt_per_day(df_row):
    max_cnt_per_day = _build_max_cnt_per_day(df_row)
    return sum(max_cnt_per_day.values())


def get_max_cnt_per_day(df_row):
    max_cnt_per_day = _build_max_cnt_per_day(df_row)
    return max(max_cnt_per_day.values()) if max_cnt_per_day else pd.NA
