"""
confirm_exp.py -- does landmark confirmation fix the false-alarm failure?  (E2 + confirmation)

    python confirm_exp.py              # 30 seeds x 4 false-alarm rates x {NN-C, GNN-C}; ~10 min; resumable

NN-C / GNN-C = NN / GNN plus ConfirmingFilter (ekf_slam.py): a new landmark is tentative until it has been
seen twice (a matched tentative landmark does not update the filter); tentative landmarks not confirmed within
3 steps are deleted. Same seeds and worlds as E2, so results pair with the NN / GNN rows of results/clutter.jsonl.
Output: results/confirm.jsonl.  
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from concurrent.futures import ProcessPoolExecutor

import run_experiment as R
import sweeps
from simulator import simulate_trial

OUT = "results/confirm.jsonl"
RUN = {"NN-C": R.run_nn_conf, "GNN-C": R.run_gnn_conf}


def one(a):
    ci, seed, m = a
    x, lam, cfg = sweeps.EXPERIMENTS["clutter"]["conds"][ci]
    return {"exp": "confirm", "cond": ci, "x": x, "seed": seed, "method": m, **RUN[m](simulate_trial(seed, lam, cfg))}


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        done = {(r["cond"], r["seed"], r["method"]) for r in map(json.loads, open(OUT))}
    jobs = [(c, s, m) for s in range(30) for c in range(4) for m in RUN if (c, s, m) not in done]
    print(f"{len(done)} done, {len(jobs)} to run")
    with ProcessPoolExecutor(os.cpu_count()) as ex, open(OUT, "a") as f:
        for n, r in enumerate(ex.map(one, jobs), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    print("done -> run make_final.py")
