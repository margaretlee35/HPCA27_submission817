# Copyright (c) 2023, 2026, The University of Texas at Austin
# SPDX-License-Identifier: BSD-3-Clause
"""Step 1 of the pipeline: classify every fault location in a raw CE log.

    python run.py --inputdir ./data/DDR4 --output DDR4   # -> results/DDR4_summary.csv
    python run.py --inputdir ./data/DDR5 --output DDR5   # -> results/DDR5_summary.csv

    load.prepare                        raw CSVs -> one decoded, sorted frame
                                        (load.py, schema.py)
    classify.classify_fault_by_device   -> the feature vector: one row per faulty device,
                                        with logical_fmode, physical_fmode, temporal_ftype
                                        and predictor features (classify.py)
    save_summary_csv                    -> results/<output>_summary.csv (below)
"""
import argparse
from pathlib import Path

import pandas as pd

from classify import classify_fault_by_device
from load import prepare

OUTPUT_DIR = './results/'


def parse_args():
    parser = argparse.ArgumentParser(description='Process DRAM error analysis.')
    parser.add_argument('--inputdir', type=str, help='Directory containing CSV files or a single CSV file')
    parser.add_argument('--output', type=str, help='Path to the output CSV file')
    return parser.parse_args()


def main():
    args = parse_args()
    ce_df = prepare(args.inputdir)
    feature_vector = classify_fault_by_device(ce_df)
    save_summary_csv(feature_vector, output=args.output, output_dir=OUTPUT_DIR)


# --------------------------------------------------------------------------------------
# Output: <output_dir>/<output>_summary.csv.  Dates as YYYY-MM-DD, also inside the
# error_date lists.
# --------------------------------------------------------------------------------------
DATE_COLUMNS = ['first_error_date', 'last_error_date']


def save_summary_csv(feature_vector, output, output_dir):
    """Write classify_fault_by_device's frame; `output` may already end in .csv."""
    name = output if output.endswith('.csv') else output + '_summary.csv'
    path = Path(output_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    out = feature_vector.reset_index(drop=True)
    if not out.empty:
        out = out.assign(**{c: out[c].dt.strftime('%Y-%m-%d') for c in DATE_COLUMNS},
                         error_date=out['error_date'].apply(_format_value))
    out.to_csv(path, index=False)


def _format_value(value):
    """Nested lists -> "[a, b, ...]"; timestamps -> YYYY-MM-DD; whole floats -> int."""
    if isinstance(value, list):
        return '[' + ', '.join(str(_format_value(v)) for v in value) + ']'
    if isinstance(value, pd.Timestamp):
        return value.strftime('%Y-%m-%d')
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


if __name__ == '__main__':
    main()
