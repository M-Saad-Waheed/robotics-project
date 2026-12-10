"""
bench_runtime.py -- controlled runtime benchmark (single process, single BLAS thread).

    python bench_runtime.py            # ~4-6 min; writes results/runtime_bench.json (merged, so re-runs add data)

Sweep timings are unreliable (since parallel workers contend for the CPU), so the cost figure/table in the
report come from this script.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import run_experiment as R
from simulator import simulate_trial
from sweeps import STRESS

PLAN = {0.25: 2, 1.0: 2, 4.0: 2}          # patch density -> number of seeds
METHODS = {"NN": R.run_nn, "GNN": R.run_gnn, "JCBB": R.run_jcbb, "MHT": R.run_mht}

def main(only=None):
    path = "results/runtime_bench.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    for lam, n in PLAN.items():
        if only is not None and lam not in only:
            continue
        for m, fn in METHODS.items():
            key = f"{m}|{lam}"
            if key in out and len(out[key]) >= n:
                continue
            vals = []
            for seed in range(n):
                r = fn(simulate_trial(seed, lam, STRESS))
                if r["diverged"] == 0:
                    vals.append(r["runtime_ms"])
                print(f"{m:5s} density {lam:<5g} seed {seed}: {r['runtime_ms']:.1f} ms/step (diverged={r['diverged']:.0f})", flush=True)
            out[key] = vals
            json.dump(out, open(path, "w"))
    print("saved", path)

if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or None)
