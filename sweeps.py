"""
sweeps.py -- run an experiment sweep: parallel, resumable, results appended as JSON lines.

    python sweeps.py --exp patch   --trials 30 --mht-trials 30     # E1: main experiment
    python sweeps.py --exp clutter --trials 30 --mht-trials 30     # E2: false-alarm robustness
    python sweeps.py --exp drift   --trials 30 --mht-trials 30     # E3: pose uncertainty (appendix)
    python sweeps.py --exp uniform --trials 20 --no-mht            # E4: uniform layout (baseline)

Every (condition, seed, method) is one job written to results/<exp>.jsonl as soon as it
finishes, so you can stop (Ctrl-C) and rerun the same command: finished jobs are skipped.
Seeds are shared across methods and conditions (paired design). After running the sweep, execute
    python make_final.py
to generate our final tables and plots.

Experiments
  patch   : sparse background + a DENSE patch on the loop's east leg; sweep the patch density.
            The robot arrives with large pose uncertainty exactly where landmarks are packed.
  drift   : fixed dense patch, sweep heading drift sigma_w -> pose uncertainty at the patch.
  clutter : fixed patch density, sweep false alarms per scan (ghost landmarks).
  uniform : the original uniform-density layout with the default (easy) noise.
"""
from __future__ import annotations

import os
# One BLAS thread per worker process. Without this, N workers x N BLAS threads oversubscribe the CPU
# and every job (JCBB/MHT especially) runs many times slower. Must happen BEFORE numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace

import run_experiment as R
from simulator import LAMBDAS, SimConfig, simulate_trial

# Scenario definitions
# STRESS: patch layout, moderate noise, NO clutter (so ambiguity between real landmarks is
# what we measure; clutter has its own experiment).
STRESS = replace(SimConfig(), layout="patch", bg_density=0.03, sigma_phi=0.03, sigma_r=0.12,
                 sigma_w=0.06, sigma_v=0.08, clutter_rate=0.0)
PATCH_LAMBDAS = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]

EXPERIMENTS = {
    "patch": dict(
        title="Dense-patch density sweep",
        xlabel=r"patch density (landmarks / m$^2$)",
        conds=[(lam, lam, STRESS) for lam in PATCH_LAMBDAS]),
    "drift": dict(
        title="Heading-drift sweep (patch density 2.0)",
        xlabel=r"heading noise $\sigma_\omega$ (rad/s)",
        conds=[(sw, 2.0, replace(STRESS, sigma_w=sw)) for sw in (0.02, 0.04, 0.06, 0.08, 0.10)]),
    "clutter": dict(
        title="False-alarm sweep (patch density 1.0)",
        xlabel="false alarms per scan",
        conds=[(cr, 1.0, replace(STRESS, clutter_rate=cr)) for cr in (0.0, 0.1, 0.3, 0.6)]),
    "uniform": dict(
        title="Uniform landmark density (default noise)",
        xlabel=r"landmark density (per m$^2$)",
        conds=[(lam, lam, SimConfig()) for lam in LAMBDAS]),
}
METHODS = {**R.RUNNERS, "MHT": R.run_mht}
ORDER = ["Oracle", "NN", "GNN", "JCBB", "JCBB-WS", "MHT"]


def job(args):
    exp, ci, seed, method = args
    x, lam, cfg = EXPERIMENTS[exp]["conds"][ci]
    try:
        td = simulate_trial(seed, lam, cfg)
        m = METHODS[method](td)
        return {"exp": exp, "cond": ci, "x": x, "seed": seed, "method": method, **m}
    except Exception:
        traceback.print_exc()
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--trials", type=int, default=30, help="seeds for Oracle/NN/GNN/JCBB")
    ap.add_argument("--mht-trials", type=int, default=30, help="seeds (the first ones) for MHT")
    ap.add_argument("--no-mht", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--budget", type=float, default=float("inf"),
                    help="stop launching new jobs after this many seconds (re-run to continue)")
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    out = f"results/{a.exp}.jsonl"
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["cond"], r["seed"], r["method"]))

    n_cond = len(EXPERIMENTS[a.exp]["conds"])
    jobs = []
    for seed in range(a.trials):                       # seed-major: partial results stay balanced
        for ci in range(n_cond):
            for m in ORDER:
                if m == "MHT" and (a.no_mht or seed >= a.mht_trials):
                    continue
                if (ci, seed, m) not in done:
                    jobs.append((a.exp, ci, seed, m))
    print(f"{a.exp}: {len(done)} jobs already done, {len(jobs)} to run, {a.procs} processes")
    if not jobs:
        return

    t0, n = time.time(), 0
    with ProcessPoolExecutor(a.procs) as ex, open(out, "a") as f:
        it, pending = iter(jobs), set()

        def submit():
            try:
                pending.add(ex.submit(job, next(it)))
            except StopIteration:
                pass

        for _ in range(a.procs * 2):
            submit()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fu in finished:
                pending.discard(fu)
                r = fu.result()
                if r:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                n += 1
                if n % 25 == 0:
                    print(f"  {n}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed", flush=True)
                if time.time() - t0 < a.budget:
                    submit()
    left = len(jobs) - n
    print(f"finished {n} jobs in {time.time() - t0:.0f}s" + (f"; {left} left, re-run to continue" if left else ""))


if __name__ == "__main__":
    main()
