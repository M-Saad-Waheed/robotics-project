"""
mht.py -- Reid-style multiple-hypothesis SLAM, per scan, with beam pruning.

A hypothesis = one complete EKF-SLAM filter (own mu, Sigma, landmark list) + a running
log-score. At each scan, every hypothesis:
  1. proposes its M best joint assignments of the scan's measurements (Murty's k-best
     over a cost matrix whose columns are: existing landmarks | NEW landmark | FALSE ALARM),
  2. scores each assignment EXACTLY (one joint Gaussian over the matched set + density
     terms for new landmarks / false alarms) and applies it to a copy of its filter.
Then all children are pooled and pruned (score ratio + beam of K). The best-scoring
hypothesis is reported. Decisions are deferred: a second-best assignment can overtake the
best one later if the evidence accumulates, which is what distinguishes MHT from GNN
(GNN is the K = 1, M = 1 special case, up to the score definition).

Density terms (must be in the same units as the Gaussian: per metre per radian):
  a point process with density rho per m^2 has density rho * r in (r, phi) coordinates,
  so   beta_new(r) = new_density * r        beta_fa(r) = (clutter_rate / sector_area) * r.
`new_density` is the one tuning knob (prior landmarks per m^2 of not-yet-mapped world); it is
chosen on held-out seeds by tune_mht.py.

Same interface as SingleHypothesisFilter: .predict(u), .step(scan), .best
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from association import candidate_landmarks, chi2_gate, pair_stats
from ekf_slam import DISCARD, NEW, EKFSlam
from simulator import Scan

BIG = 1e9     # finite stand-in for "forbidden" (linear_sum_assignment dislikes inf)


# Murty's k-best assignments
def _solve_constrained(cost, force, forbid):
    """Best assignment of every row to a distinct column, given forced and forbidden
    (row, col) pairs. Returns (total_cost, cols) or None if infeasible."""
    C = cost.copy()
    for r, c in forbid:
        C[r, c] = BIG
    for r, c in force:
        keep = cost[r, c]
        C[r, :] = BIG
        C[:, c] = BIG
        C[r, c] = keep
    rows, cols = linear_sum_assignment(C)
    picked = C[rows, cols]
    if (picked >= BIG).any():
        return None
    return float(picked.sum()), cols


def murty_k_best(cost: np.ndarray, k: int) -> list:
    """Up to k lowest-cost assignments (each row -> distinct column), cheapest first.
    Returns [(total_cost, cols), ...] where cols[i] is the column for row i.

    Why the partition enumerates every assignment exactly once: a popped solution with
    free pairs p1..pn spawns subproblems  S_i = {p1..p_{i-1} forced, p_i forbidden}.
    Any other assignment disagrees with the popped one on some pair. Take the FIRST
    pair (in order) where it differs: it lies in exactly one S_i. So the subproblems
    are disjoint and cover everything except the popped solution itself."""
    first = _solve_constrained(cost, [], [])
    if first is None:
        return []
    tie = itertools.count()                     # tie-breaker so the heap never compares arrays
    heap = [(first[0], next(tie), first[1], [], [])]
    out = []
    while heap and len(out) < k:
        total, _, cols, force, forbid = heapq.heappop(heap)
        out.append((total, cols))
        forced = set(force)
        free = [(r, int(c)) for r, c in enumerate(cols) if (r, int(c)) not in forced]
        acc = list(force)
        for r, c in free:
            sub_forbid = forbid + [(r, c)]
            sol = _solve_constrained(cost, acc, sub_forbid)
            if sol is not None:
                heapq.heappush(heap, (sol[0], next(tie), sol[1], list(acc), sub_forbid))
            acc = acc + [(r, c)]
    return out


# Hypotheses and the tracker
@dataclass
class Hypothesis:
    # One EKF-SLAM filter, its log-score, and the association that produced it (kept for scoring).
    slam: EKFSlam
    log_score: float = 0.0
    last_assoc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    last_tags_before: list = field(default_factory=list)


class MHT:
    # Beam of K hypotheses, each expanded into its M best assignments per scan

    def __init__(self, slam0: EKFSlam, K: int = 8, children_per_hyp: int = 3,
                 log_ratio: float = 12.0, new_density: float = 0.02, p_gate: float = 0.99):
        self.K, self.M, self.log_ratio = K, children_per_hyp, log_ratio
        self.new_density = new_density
        cfg = slam0.cfg
        self.sector_area = 0.5 * cfg.max_range ** 2 * cfg.fov
        self.fa_density = max(cfg.clutter_rate, 1e-3) / self.sector_area
        self.d2_gate = chi2_gate(2, p_gate)
        self.hyps = [Hypothesis(slam0)]

    # Interface: predict(u), step(scan), best, ambiguity
    @property
    def best(self) -> EKFSlam:
        return self.hyps[0].slam

    @property
    def ambiguity(self) -> float:
        return float("nan")

    def predict(self, u):
        for h in self.hyps:
            h.slam.predict(u)

    def step(self, scan: Scan):
        children = []
        for h in self.hyps:
            children.extend(self._expand(h, scan))
        self.hyps = self._prune(children)
        b = self.hyps[0]
        return b.last_assoc, b.last_tags_before

    # Expansion and pruning 
    def _expand(self, hyp: Hypothesis, scan: Scan):
        kids = []
        for assoc in self._candidate_assignments(hyp.slam, scan)[: self.M]:
            ll = self._log_likelihood(hyp.slam, scan, assoc)    # scored on the PARENT's prediction
            child = hyp.slam.copy()
            tags_before = list(child.lm_tags)
            child.apply(scan, assoc)
            kids.append(Hypothesis(child, hyp.log_score + ll, assoc, tags_before))
        return kids

    def _prune(self, hyps):
        hyps.sort(key=lambda h: -h.log_score)
        best = hyps[0].log_score
        hyps = [h for h in hyps if h.log_score > best - self.log_ratio][: self.K]
        for h in hyps:
            h.log_score -= best          # only score differences matter
        return hyps

    # Densities 
    def _log_beta_new(self, r: float) -> float:
        return float(np.log(self.new_density * max(r, 1e-3)))

    def _log_beta_fa(self, r: float) -> float:
        return float(np.log(self.fa_density * max(r, 1e-3)))

    # Hypothesis generation for ONE parent
    def _candidate_assignments(self, slam: EKFSlam, scan: Scan) -> list:
        """Up to M best assignments, best first. Cost matrix rows = measurements, columns =
        [existing candidate landmarks | NEW (one per measurement) | FALSE ALARM (one per
        measurement)]. Real-pair cost = -log N(nu; 0, S) of the single pair (gated);
        NEW / FA cost = -log beta. Single-pair costs ignore pose-induced correlation, so
        this is only the cheap generator; _log_likelihood scores the full assignment."""
        m = len(scan.z)
        if m == 0:
            return [np.zeros(0, dtype=int)]
        cands = candidate_landmarks(slam)
        c = len(cands)
        cost = np.full((m, c + 2 * m), BIG)
        if c:
            D2, logdetS = pair_stats(slam, scan.z, cands)
            pair_cost = 0.5 * (D2 + logdetS[None, :] + 2 * np.log(2 * np.pi))   # -log N(nu; 0, S), 2-D
            cost[:, :c] = np.where(D2 < self.d2_gate, pair_cost, BIG)
        for i in range(m):
            r = scan.z[i, 0]
            cost[i, c + i] = -self._log_beta_new(r)
            cost[i, c + m + i] = -self._log_beta_fa(r)
        out = []
        for _, cols in murty_k_best(cost, self.M):
            assoc = np.empty(m, dtype=int)
            for i, col in enumerate(cols):
                assoc[i] = int(cands[col]) if col < c else (NEW if col < c + m else DISCARD)
            out.append(assoc)
        return out

    # Exact score of a full assignment 
    def _log_likelihood(self, slam: EKFSlam, scan: Scan, assoc: np.ndarray) -> float:
        """log p(scan | assignment): one joint Gaussian over the matched set (shared pose
        error couples the pairs, same reason JCBB exists) + log beta for each NEW and each
        false alarm (DISCARD)."""
        ll = 0.0
        matched = np.where(assoc >= 0)[0]
        if len(matched):
            nu, S, _, _ = slam.joint_innovation(scan.z[matched], [int(a) for a in assoc[matched]])
            ll = -0.5 * (float(nu @ np.linalg.solve(S, nu)) + np.linalg.slogdet(2 * np.pi * S)[1])
        for i in np.where(assoc == NEW)[0]:
            ll += self._log_beta_new(scan.z[i, 0])
        for i in np.where(assoc == DISCARD)[0]:
            ll += self._log_beta_fa(scan.z[i, 0])
        return ll
