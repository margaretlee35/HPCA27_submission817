# HPCA27_submission817

Field-study analysis of DRAM correctable (CE) and uncorrectable (UCE / DUE) errors. It
produces the paper's two replay tables, `replay/tables/policy_cost.csv` and
`replay/tables/history_window.csv`.

## License

Copyright (c) 2026, The University of Texas at Austin. BSD 3-Clause; see [`LICENSE`](LICENSE).

`process_ce/` extends `dram_error_sim/` of
[DRAM_FAULT_SIM](https://github.com/jeageun/DRAM_FAULT_SIM/tree/main/dram_error_sim)
(Copyright 2023, The University of Texas at Austin, BSD 3-Clause): Jeageun Jung and
Mattan Erez, "Predicting Future-System Reliability with a Component-Level DRAM Fault
Model", MICRO '23, https://doi.org/10.1145/3613424.3614294.

## Setup

    conda env create -f environment.yml
    conda activate dram_error

## Run

`process_ce/schema.py` and `process_uce/schema.py`, which map the proprietary log schema
to the columns the code uses, are placeholders, so the scripts below do not run as released.

`data/`, `results/` and `output/` are gitignored. Run each block from the directory it `cd`s into.

```bash
# 1. classify CE logs -> process_ce/results/<gen>_summary.csv
cd process_ce
python run.py --inputdir ./data/DDR4 --output DDR4

# 2. label faults with UCEs -> process_uce/results/DDR4_uce.csv
cd ../process_uce
python process_uce.py --ce-fault ../process_ce/results/DDR4_summary.csv --output results/DDR4_uce.csv --uce-event data/uce_full.csv --ddr-generation DDR4
python swap_cand.py results/DDR4_fault.csv --output results/DDR4_swap_cand.csv

# 3. repair-policy replay -> replay/tables/
cd ../replay
bash policy_cost_table.sh > output/policy_cost_table.log 2>&1
bash history_window_table.sh > output/history_window_table.log 2>&1
```

See [`replay/README.md`](replay/README.md) for the replay.
