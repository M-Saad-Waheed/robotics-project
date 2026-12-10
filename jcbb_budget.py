"""
jcbb_budget.py -- does JCBB's node budget explain why it does not beat GNN at high ambiguity?

    python jcbb_budget.py            # patch density 4, seeds 0-9, budgets 1000 and 3000 (~10 min, resumable)

JCBB(300) and GNN rows are read from results/patch.jsonl (same seeds -> paired). Output:
results/jcbb_budget.jsonl, and a summary table printed at the end (also saved to results/jcbb_budget.txt).
Read it as: if accuracy climbs from JCBB(300) toward/above GNN as the budget grows, the budget was the problem.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_experiment as R
import sweeps
from association import JCBBAssociator
from simulator import simulate_trial

COND = 5                       # patch density 4 (highest ambiguity)
SEEDS = range(10)
BUDGETS = (1000, 3000)
OUT = "results/jcbb_budget.jsonl"


def one(a):
    budget, seed = a
    x, lam, cfg = sweeps.EXPERIMENTS["patch"]["conds"][COND]
    td = simulate_trial(seed, lam, cfg)
    r = R.run_filter(R._single(JCBBAssociator, max_nodes=budget), td)
    return dict(budget=budget, seed=seed, **r)


def censored(r):
    return 5.0 if r["diverged"] else r["pose_rmse_lap2"]


def summary():
    ref = {(r["method"], r["seed"]): r for r in map(json.loads, open("results/patch.jsonl")) if r["cond"] == COND}
    new = {(r["budget"], r["seed"]): r for r in map(json.loads, open(OUT))}
    seeds = [s for s in SEEDS if all((b, s) in new for b in BUDGETS)]
    lines = [f"JCBB node budget, patch density 4, {len(seeds)} paired seeds",
             f"{'method':12s} {'accuracy':>9s} {'wrong':>7s} {'lap2 RMSE':>10s} {'diverged':>9s} {'ms/step':>8s}"]
    rows = [("GNN", [ref[("GNN", s)] for s in seeds]), ("JCBB(300)", [ref[("JCBB", s)] for s in seeds])]
    rows += [(f"JCBB({b})", [new[(b, s)] for s in seeds]) for b in BUDGETS]
    for name, rs in rows:
        lines.append(f"{name:12s} {np.mean([r['assoc_acc'] for r in rs]):9.3f} {np.mean([r['wrong_match'] for r in rs]):7.3f} "
                     f"{np.mean([censored(r) for r in rs]):10.2f} {int(sum(r['diverged'] for r in rs)):9d} "
                     f"{np.median([r['runtime_ms'] for r in rs]):8.1f}")
    txt = "\n".join(lines)
    print(txt)
    open("results/jcbb_budget.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        done = {(r["budget"], r["seed"]) for r in map(json.loads, open(OUT))}
    jobs = [(b, s) for s in SEEDS for b in BUDGETS if (b, s) not in done]
    print(f"{len(done)} done, {len(jobs)} to run")
    with ProcessPoolExecutor(os.cpu_count()) as ex, open(OUT, "a") as f:
        for r in ex.map(one, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"  budget {r['budget']} seed {r['seed']}: acc {r['assoc_acc']:.3f}, {r['runtime_ms']:.0f} ms/step", flush=True)
    summary()
