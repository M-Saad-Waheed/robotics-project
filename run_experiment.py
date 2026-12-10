"""
run_experiment.py -- runs a filter on one TrialData set and computes all metrics (used by sweeps.py).

    python run_experiment.py --check            # oracle sanity check
    python run_experiment.py --pilot            # all methods, few seeds, one density, timings

run_filter() defines every metric reported in the paper.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from association import (GNNAssociator, JCBBAssociator, NNAssociator, OracleAssociator,
                         candidate_landmarks, chi2_gate, pair_stats)
from ekf_slam import NEW, ConfirmingFilter, EKFSlam, SingleHypothesisFilter
from simulator import SimConfig, TrialData, dead_reckon, simulate_trial, wrap_angle

DIVERGE_POS_ERR = 5.0     # metres: a trial "diverged" if position error ever exceeds this


# Scoring one association step against ground truth
def score_assoc(assoc, tags_before, ids, c):
    """Update the counters c for one scan. tags_before = true ids of the landmarks that existed
    when the association was made; a NEW for an id already in the map counts as a duplicate."""
    seen = set(t for t in tags_before if t >= 0)
    for a, g in zip(assoc, ids):
        g = int(g)
        if g >= 0:                                   # real landmark detection
            c["n_true"] += 1
            if a >= 0:
                c["correct" if tags_before[a] == g else "wrong"] += 1
            elif a == NEW:
                c["dup" if g in seen else "correct"] += 1    # new landmark that already existed = duplicate
            else:
                c["discard"] += 1
        else:                                        # clutter
            if a >= 0:
                c["false_match"] += 1
            elif a == NEW:
                c["ghost"] += 1


def impostor_counts(slam, scan, d2_gate):
    """For labelled detections: (how many, how many have at least one wrong landmark in their gate,
    total gated candidates). Uses the true ids, so it is a diagnostic only."""
    sel = np.where(scan.ids >= 0)[0]
    cands = candidate_landmarks(slam)
    if len(sel) == 0 or len(cands) == 0:
        return len(sel), 0, 0
    D2, _ = pair_stats(slam, scan.z[sel], cands)
    ic = D2 < d2_gate
    tags = np.array(slam.lm_tags)[cands]
    imp = ic & (tags[None, :] != scan.ids[sel][:, None])
    return len(sel), int(imp.any(axis=1).sum()), int(ic.sum())


def run_filter(make_filter, td: TrialData, probe: bool = False) -> dict:
    """Run one filter over one trial and return all metrics (accuracy, wrong-match rate, lap-2 RMSE,
    divergence, runtime, ...). A run that exceeds DIVERGE_POS_ERR is stopped and charged that error
    for the remaining steps. probe=True (used for the oracle) also measures the impostor rate."""
    filt = make_filter(td)
    T = len(td.controls)
    lap = T // td.cfg.n_laps
    probe_n = probe_imp = probe_gated = 0
    d2_gate = chi2_gate(2, 0.99)
    pos_err = np.zeros(T + 1)
    nees = np.full(T + 1, np.nan)
    amb = []
    c = dict(n_true=0, correct=0, wrong=0, dup=0, discard=0, false_match=0, ghost=0)
    diverged = False
    n_run = T
    t0 = time.perf_counter()
    try:
        for t in range(T):
            filt.predict(td.controls[t])
            if probe:
                n_, i_, g_ = impostor_counts(filt.best, td.scans[t], d2_gate)
                probe_n, probe_imp, probe_gated = probe_n + n_, probe_imp + i_, probe_gated + g_
            assoc, tags_before = filt.step(td.scans[t])
            score_assoc(assoc, tags_before, td.scans[t].ids, c)
            amb.append(filt.ambiguity)
            s = filt.best
            e = np.array([*(s.mu[:2] - td.poses[t + 1, :2]), wrap_angle(s.mu[2] - td.poses[t + 1, 2])])
            pos_err[t + 1] = np.hypot(e[0], e[1])
            if t >= 1:   # at t=0 the pose covariance is rank 2 (V Q V^T), so NEES is meaningless
                nees[t + 1] = e @ np.linalg.solve(s.Sigma[:3, :3], e)
            if not np.isfinite(pos_err[t + 1]) or pos_err[t + 1] > DIVERGE_POS_ERR:
                diverged = True
                n_run = t + 1
                # censor: the unsimulated remainder is charged at >= DIVERGE_POS_ERR (never zeros)
                pos_err[t + 1:] = np.maximum(pos_err[t + 1], DIVERGE_POS_ERR) if np.isfinite(pos_err[t + 1]) else DIVERGE_POS_ERR
                break
    except np.linalg.LinAlgError as err:
        print(f"  [LinAlgError at t={t}, seed={td.seed}: {err}]")   # never swallow this silently
        diverged = True
        n_run = t + 1
        pos_err[t + 1:] = DIVERGE_POS_ERR
    runtime = (time.perf_counter() - t0) / max(n_run, 1)

    s = filt.best
    # map error over landmarks that came from a real detection, first copy of each tag
    tags = np.array(s.lm_tags)
    first = {}
    for j, g in enumerate(tags):
        if g >= 0 and g not in first:
            first[g] = j
    if first:
        errs = [np.sum((s.landmarks()[j] - td.landmarks[g]) ** 2) for g, j in first.items()]
        map_rmse = float(np.sqrt(np.mean(errs)))
    else:
        map_rmse = float("nan")

    n_ev = max(c["n_true"], 1)
    return dict(
        pose_rmse=float(np.sqrt(np.mean(pos_err[1:] ** 2))),
        pose_rmse_lap2=float(np.sqrt(np.mean(pos_err[lap + 1:] ** 2))),   # revisit phase
        max_err=float(np.nanmax(pos_err)),
        impostor_rate=probe_imp / probe_n if probe_n else float("nan"),   # oracle run only
        mean_gated=probe_gated / probe_n if probe_n else float("nan"),    # oracle run only
        final_err=float(pos_err[-1]) if not diverged else float("nan"),
        map_rmse=map_rmse,
        anees=float(np.nanmean(nees[2:])),          # ideal ~3 (state dim); compare to ORACLE
        assoc_acc=c["correct"] / n_ev,
        wrong_match=c["wrong"] / n_ev,
        duplicates=float(c["dup"]),
        ghosts=float(c["ghost"]),
        false_match=float(c["false_match"]),
        diverged=float(diverged),
        confusion=float(np.nanmean(amb)) if np.any(np.isfinite(amb)) else float("nan"),
        runtime_ms=1e3 * runtime,
        n_landmarks_est=float(s.n_lm),
    )


# Runners (must be TOP-LEVEL functions so multiprocessing can pickle them)
def _single(assoc_cls, **kw):
    return lambda td: SingleHypothesisFilter(EKFSlam(td.cfg, td.poses[0]), assoc_cls(**kw))


def run_oracle(td): return run_filter(_single(OracleAssociator), td, probe=True)
def run_nn(td):     return run_filter(_single(NNAssociator), td)
def run_gnn(td):    return run_filter(_single(GNNAssociator), td)
def run_jcbb(td):   return run_filter(_single(JCBBAssociator), td)
def run_jcbb_ws(td): return run_filter(_single(JCBBAssociator, warm_start=True), td)


def mht_new_density(default=0.02):
    """MHT's new-landmark prior density: read from results/mht_tuning.json (which is written by
    tune_mht.py on held-out seeds) if it exists, otherwise the default."""
    import json, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mht_tuning.json")
    return json.load(open(p))["best"] if os.path.exists(p) else default


def run_mht(td):
    from mht import MHT
    nd = mht_new_density()
    return run_filter(lambda td: MHT(EKFSlam(td.cfg, td.poses[0]), new_density=nd), td)


def run_gnn_conf(td):
    return run_filter(lambda td: ConfirmingFilter(EKFSlam(td.cfg, td.poses[0]), GNNAssociator()), td)


def run_nn_conf(td):
    return run_filter(lambda td: ConfirmingFilter(EKFSlam(td.cfg, td.poses[0]), NNAssociator()), td)


RUNNERS = {"Oracle": run_oracle, "NN": run_nn, "GNN": run_gnn, "JCBB": run_jcbb, "JCBB-WS": run_jcbb_ws}


# Modes
def mode_check(n=3, lam=0.1, cfg=SimConfig()):
    """Oracle sanity check: pose error far below dead reckoning, ANEES near 3, accuracy 1."""
    for seed in range(n):
        td = simulate_trial(seed, lam, cfg)
        r = run_oracle(td)
        dr = np.linalg.norm(dead_reckon(td)[:, :2] - td.poses[:, :2], axis=1)
        print(f"seed {seed}: dead-reckon final err {dr[-1]:.2f} m | oracle "
              + " ".join(f"{k}={v:.3g}" for k, v in r.items()))


def mode_pilot(n=3, lam=0.2, cfg=SimConfig()):
    """Run every method on a few seeds at one density and print the headline metrics."""
    runners = dict(RUNNERS)
    for seed in range(n):
        td = simulate_trial(seed, lam, cfg)
        for name, fn in runners.items():
            r = fn(td)
            print(f"seed {seed} {name:6s}: acc={r['assoc_acc']:.2f} wrong={r['wrong_match']:.2f} "
                  f"pose_rmse={r['pose_rmse']:.2f} map_rmse={r['map_rmse']:.2f} "
                  f"anees={r['anees']:.1f} div={r['diverged']:.0f} "
                  f"conf={r['confusion']:.2f} ms/step={r['runtime_ms']:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.check:
        mode_check()
    elif a.pilot:
        mode_pilot()
    else:
        ap.print_help()
