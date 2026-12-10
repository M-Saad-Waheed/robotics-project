# Data association in EKF-SLAM under increasing landmark ambiguity

Code for final project of TTIC 31170. It compares nearest neighbour (NN), global nearest neighbour (GNN),
joint compatibility branch and bound (JCBB) and a Reid-style multiple-hypothesis tracker (MHT) against an oracle
with known correspondences, on simulated range-bearing data. 

Requirements: Python 3.10+, `numpy`, `scipy`, `matplotlib`.

## Files

| File | What it does |
|---|---|
| `simulator.py` | World, robot, noisy trajectory and range-bearing sensor (`simulate_trial`). Run it for a self-test. |
| `ekf_slam.py` | EKF-SLAM filter, Jacobians (checked by running the file), and the landmark-confirmation filter. |
| `association.py` | Oracle, NN, GNN and JCBB associators and the gating utilities. |
| `mht.py` | Multiple-hypothesis tracker (Murty's k-best assignments, beam pruning). |
| `run_experiment.py` | Runs one filter on one trial and computes every metric (`run_filter`). |
| `sweeps.py` | Parallel, resumable sweeps over many seeds and conditions; writes `results/*.jsonl`. |
| `bench_runtime.py` | Single-thread runtime benchmark (since sweep timings are not reliable). |
| `tune_mht.py` | Picks MHT's new-landmark prior on held-out seeds. |
| `jcbb_budget.py` | JCBB node-budget ablation. |
| `confirm_exp.py` | Landmark confirmation test on the false-alarm sweep. |
| `make_final.py` | Builds all figures and tables for the paper from `results/`. |

## Reproducing the results

Run from this folder, in this order. Sweeps can be stopped (Ctrl-C) and re-run; finished jobs are skipped.

```
python ekf_slam.py                      # Jacobian check
python run_experiment.py --check        # oracle sanity check

python tune_mht.py                      # MHT prior on held-out seeds (writes results/mht_tuning.json)
python sweeps.py --exp patch   --trials 30 --mht-trials 30   # E1: main experiment (patch-density sweep)
python sweeps.py --exp clutter --trials 30 --mht-trials 30   # E2: false alarms
python sweeps.py --exp drift   --trials 30 --mht-trials 30   # E3: heading drift (appendix)
python sweeps.py --exp uniform --trials 20 --no-mht          # E4: uniform layout (appendix)

python bench_runtime.py                 # runtimes
python jcbb_budget.py                   # JCBB budget ablation
python confirm_exp.py                   # confirmation test

python make_final.py                    # figures, tables and key_numbers.txt in report/final/
```

The raw per-trial results used in the paper are in `results/`. The experiments are labelled E1 to E4 as in
the paper. Seeds are shared across methods, so every comparison is paired.

Notes: `sweeps.py` pins BLAS to one thread per worker (otherwise parallel runs are far slower). On Windows, run
scripts from a terminal, not by importing them, because the sweeps use multiprocessing.
