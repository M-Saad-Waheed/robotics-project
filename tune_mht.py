"""
tune_mht.py -- pick MHT's new-landmark density on HELD-OUT seeds (100-107, which are never used in the sweeps).

    python tune_mht.py          # ~3-5 min; writes results/mht_tuning.json ("best" is used by run_mht afterwards)

Criterion: lowest mean censored lap-2 RMSE, at patch density 2 (mid-difficulty), 8 seeds.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import run_experiment as R
import sweeps
from ekf_slam import EKFSlam
from simulator import simulate_trial

GRID = (0.02, 0.05, 0.1, 0.2)
SEEDS = range(100, 108)


def one(a):
    nd, s = a
    from mht import MHT
    td = simulate_trial(s, 2.0, sweeps.STRESS)
    r = R.run_filter(lambda td: MHT(EKFSlam(td.cfg, td.poses[0]), new_density=nd), td)
    rm = 5.0 if r["diverged"] else r["pose_rmse_lap2"]
    return nd, s, r["assoc_acc"], r["duplicates"], rm, r["diverged"]


if __name__ == "__main__":
    jobs = [(nd, s) for s in SEEDS for nd in GRID]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(one, jobs))
    table = {}
    for nd in GRID:
        v = [r for r in res if r[0] == nd]
        table[nd] = dict(acc=float(np.mean([x[2] for x in v])), dup=float(np.mean([x[3] for x in v])),
                         rmse=float(np.mean([x[4] for x in v])), div=int(sum(x[5] for x in v)))
        print(f"new_density {nd:<5}: acc {table[nd]['acc']:.3f}  duplicates {table[nd]['dup']:.1f}  "
              f"censored lap-2 RMSE {table[nd]['rmse']:.2f}  diverged {table[nd]['div']}/{len(SEEDS)}")
    best = min(GRID, key=lambda nd: table[nd]["rmse"])
    os.makedirs("results", exist_ok=True)
    json.dump({"best": best, "table": {str(k): v for k, v in table.items()}}, open("results/mht_tuning.json", "w"))
    print("best:", best, "-> saved results/mht_tuning.json")
