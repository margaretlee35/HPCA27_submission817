# Copyright (c) 2023, 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Find and read the raw CE log CSVs."""
import glob
import os

import dask.dataframe as dd

from schema import apply_schema


def prepare(input_path):
    files = find_csvs(input_path)
    raw = read_csv(files).compute()
    ce_df = apply_schema(raw)
    return ce_df


def find_csvs(input_path):
    """A directory of CSVs, or one CSV file."""
    if os.path.isdir(input_path):
        pattern = os.path.join(input_path, '*.csv')
        files = glob.glob(pattern)
        if not files:
            raise FileNotFoundError(f"No CSV files found with pattern: {pattern!r}")
        return files
    if os.path.isfile(input_path) and input_path.lower().endswith('.csv'):
        return [input_path]
    raise FileNotFoundError(f"Input path must be a CSV file or directory of CSV files: {input_path!r}")


def read_csv(files):
    # all columns as text; schema.py sets the types
    return dd.read_csv(files, dtype=str, include_path_column='source_path')


def load_day(files):
    """One day's rows, input order kept."""
    return apply_schema(read_csv(files).compute(), sort=False)
