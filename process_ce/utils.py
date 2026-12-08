# Copyright (c) 2023, 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Generic helpers for classify.py: list-valued groupby, flattening, masks."""
import numpy as np
import pandas as pd
import swifter  # noqa: F401  (.swifter accessor)

from schema import METADATA_COLUMNS

# groupby_agg: first value (METADATA_COLUMNS) / list per group / flattened list (the rest)
NO_FLATTEN_COLUMNS = [
    'error_date',
    'err_cnt_per_day',
]


def safe_min(seq):
    flat_seq = flatten_sequence(seq)
    return min(flat_seq) if len(flat_seq) > 0 else 0


def safe_max(seq):
    flat_seq = flatten_sequence(seq)
    return max(flat_seq) if len(flat_seq) > 0 else 0


def count_unique(seq):
    return len(set(flatten_sequence(seq)))


def span(seq):
    flat_seq = flatten_sequence(seq)
    return max(flat_seq) - min(flat_seq) if len(flat_seq) > 0 else 0


def mask_unique(df, entry, *, eq_count= None, max_count=None, min_gt_count=None):
    """count_unique == eq_count, <= max_count, > min_gt_count"""
    s = df[entry].swifter.apply(count_unique)
    mask = pd.Series(True, index=df.index)
    if eq_count is not None:
        mask &= (s == eq_count)
    if max_count is not None:
        mask &= (s <= max_count)
    if min_gt_count is not None:
        mask &= (s > min_gt_count)
    return mask


def mask_span(df, entry, *, eq_span=None, max_span=None, min_span=None):
    """span == eq_span, <= max_span, >= min_span"""
    s = df[entry].swifter.apply(span)
    mask = pd.Series(True, index=df.index)
    if eq_span is not None:
        mask &= (s == eq_span)
    if max_span is not None:
        mask &= (s <= max_span)
    if min_span is not None:
        mask &= (s >= min_span)
    return mask


def split_on_mask(df, mask):
    """(df[mask], df[~mask])"""
    return df[mask], df[~mask]


def flatten_sequence(values):
    flattened = []
    for value in values:
        if isinstance(value, (list, tuple, set, np.ndarray, pd.Series)):
            flattened.extend(flatten_sequence(list(value)))
        else:
            flattened.append(value)
    return flattened


def flatten_value(value):
    """flat list; a scalar -> [value]"""
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series)):
        flattened = []
        for item in value:
            flattened.extend(flatten_value(item))
        return flattened
    return [value]


def _flatten_values(series):
    return flatten_sequence(series)


def _first_value(series):
    return series.iloc[0]


def _grouped_values(series):
    return series.tolist()


def groupby_agg(df, group_keys):
    grouped = df.groupby(group_keys, sort=False, dropna=False)
    result = grouped.size().reset_index().drop(columns=0)

    for idx, column in enumerate(df.columns):
        if column in group_keys:
            continue

        func = (
            _first_value
            if column in METADATA_COLUMNS
            else (
                _grouped_values
                if column in NO_FLATTEN_COLUMNS
                else _flatten_values
            )
        )

        # by position: duplicate column names
        series = df.iloc[:, idx]
        aggregated = grouped[series.name].agg(func)
        if isinstance(aggregated, pd.DataFrame):
            aggregated = series.groupby(
                [df[key] for key in group_keys], sort=False, dropna=False
            ).agg(func)

        result[column] = aggregated.reset_index(drop=True)

    return result
