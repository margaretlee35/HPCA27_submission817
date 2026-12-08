# replay

Day-by-day repair-policy replay over `process_ce/data/DDR4/`, scored against
`process_uce/results/DDR4_uce.csv`. Produces `tab:policy_cost` and `tab:history_window`;
the paper's two tables are tracked in `tables/` (`policy_cost.csv`, `history_window.csv`).

## Run

From this directory, in the `dram_error` env. Finished steps are skipped, so a rerun
resumes. `SIM_MAX_WORKERS` (default 4) caps threads.

```bash
bash policy_cost_table.sh > output/policy_cost_table.log 2>&1         # tables/policy_cost.csv
bash history_window_table.sh > output/history_window_table.log 2>&1   # tables/history_window.csv
```

`policy_cost_table.sh`: snapshot pass (`simulate.py --emit-snapshots`), then
`train.py` (70/15/15 split, threshold = largest with tune recall ≥ 0.95), then one
`simulate.py` + `uce_prevention.py` per row on the test servers at T_CE 10 and 100, then
`policy_cost_table.py`.

| row | `simulate.py` |
|---|---|
| Baseline | `--policy 2` |
| Baseline + predictor | `--policy 5` |
| Baseline + page offlining | `--policy 4` |
| Ours -- platform-agnostic | `--policy 1 --server-out-all-cpus` |
| Ours | `--policy 1` |
| Ours + predictor | `--policy 3` |

`history_window_table.sh [W ...]` (default 1 3 7 14) repeats the snapshot pass and
training with `--feature-window W`, then `history_window_table.py` adds history size per
window and writes the table.

## Files

| file | role |
|---|---|
| `simulate.py` | the day loop, escalation accounting, outputs |
| `policy.py` | fault scope and each policy's repair decision |
| `features.py` | as-of-day DIMM features and DUE labels |
| `predictor.py` | model, threshold rule, `DuePredictor` |
| `train.py` | whole-fleet split, training, test scores |
| `uce_prevention.py` | which DUE DIMMs a run covered before the DUE |
| `policy_cost_table.sh`, `policy_cost_table.py` | cost model, `tables/policy_cost.csv` |
| `history_window_table.sh`, `history_window_table.py` | `tables/history_window.csv` |
