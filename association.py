"""
association.py -- the data-association rules: Oracle, NN, GNN and JCBB.

Every associator is a callable:   assoc = associator(slam, scan)
    assoc: int array with one entry per measurement in scan.z, coded as
           j >= 0 (match landmark j) / NEW / DISCARD       (further details inekf_slam.py)
An associator may read the estimated state (slam) and scan.z only. It never reads scan.ids,
except OracleAssociator, which exists as the known-correspondence reference.

NN, GNN and JCBB share the same plumbing (candidate selection, individual gating, and the
"unmatched -> NEW or DISCARD" rule) in GatedAssociator and differ only in `_assign`.
The multiple-hypothesis tracker keeps several filters at once, so it lives separately in mht.py.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from ekf_slam import DISCARD, NEW, EKFSlam
from simulator import Scan


@lru_cache(maxsize=None)
def chi2_gate(dof: int, p: float = 0.99) -> float:
    # Mahalanobis^2 threshold for a chi-square test with `dof` degrees of freedom.
    return float(chi2.ppf(p, dof))


def candidate_landmarks(slam: EKFSlam, margin: float = 3.0) -> np.ndarray:
    """Cheap pre-filter: landmarks whose estimated position is within sensor range
    (plus a margin for pose uncertainty) of the estimated pose."""
    if slam.n_lm == 0:
        return np.array([], dtype=int)
    d = np.linalg.norm(slam.landmarks() - slam.mu[:2], axis=1)
    return np.where(d < slam.cfg.max_range + margin)[0]


def individual_d2(slam: EKFSlam, z: np.ndarray, cands: np.ndarray) -> np.ndarray:
    """(m, c) matrix of squared Mahalanobis distances between measurement i and candidate
    landmark cands[k], each pair tested alone (individual compatibility)."""
    return pair_stats(slam, z, cands)[0]


def pair_stats(slam: EKFSlam, z: np.ndarray, cands: np.ndarray):
    """Returns (D2, logdetS): the (m, c) squared Mahalanobis distances and the (c,) log-determinants
    of the innovation covariances. The covariance S_j = H_j Sigma H_j^T + R and the predicted
    measurement depend only on the landmark, so they are computed once per landmark (vectorised)."""
    m, c = len(z), len(cands)
    if m == 0 or c == 0:
        return np.zeros((m, c)), np.zeros(c)
    cands = np.asarray(cands, dtype=int)
    x, y, th = slam.mu[:3]
    L = slam.landmarks()[cands]                                   # (c, 2)
    dx, dy = L[:, 0] - x, L[:, 1] - y
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    zhat = np.stack([r, np.arctan2(dy, dx) - th], axis=1)         # (c, 2); bearing re-wrapped below
    # Jacobians of h w.r.t. pose (c,2,3) and landmark (c,2,2); same formulas as measurement_jacobian
    Hx = np.zeros((c, 2, 3))
    Hl = np.zeros((c, 2, 2))
    Hx[:, 0, 0], Hx[:, 0, 1] = -dx / r, -dy / r
    Hx[:, 1, 0], Hx[:, 1, 1], Hx[:, 1, 2] = dy / q, -dx / q, -1.0
    Hl[:, 0, 0], Hl[:, 0, 1] = dx / r, dy / r
    Hl[:, 1, 0], Hl[:, 1, 1] = -dy / q, dx / q
    # covariance blocks needed: pose-pose, pose-landmark (c,3,2), landmark-landmark (c,2,2)
    Sig = slam.Sigma
    idx = 3 + 2 * cands[:, None] + np.arange(2)[None, :]          # (c, 2) state indices
    Spp = Sig[:3, :3]
    Spl = np.transpose(Sig[:3][:, idx], (1, 0, 2))                # (c, 3, 2)
    Sll = Sig[idx[:, :, None], idx[:, None, :]]                   # (c, 2, 2)
    S = (np.einsum("cij,jk,clk->cil", Hx, Spp, Hx)
         + np.einsum("cij,cjk,clk->cil", Hx, Spl, Hl)
         + np.einsum("cij,cjk,clk->cil", Hl, np.transpose(Spl, (0, 2, 1)), Hx)
         + np.einsum("cij,cjk,clk->cil", Hl, Sll, Hl)
         + slam.R)                                                 # S_j = H Sigma H^T + R, (c, 2, 2)
    d = z[:, None, :] - zhat[None, :, :]                          # (m, c, 2) innovations
    d[..., 1] = (d[..., 1] + np.pi) % (2 * np.pi) - np.pi
    det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
    D2 = (S[:, 1, 1] * d[..., 0] ** 2 - (S[:, 0, 1] + S[:, 1, 0]) * d[..., 0] * d[..., 1]
          + S[:, 0, 0] * d[..., 1] ** 2) / det                    # closed-form 2x2 quadratic form
    return D2, np.log(det)


# Oracle (knows the true correspondences)
class OracleAssociator:
    # Uses the true ids: existing landmark if already created, else NEW; clutter is ignored.

    def __call__(self, slam: EKFSlam, scan: Scan) -> np.ndarray:
        tag_to_idx = {t: j for j, t in enumerate(slam.lm_tags) if t >= 0}
        assoc = np.full(len(scan.ids), DISCARD, dtype=int)     # clutter -> ignored
        for i, g in enumerate(scan.ids):
            if g >= 0:
                assoc[i] = tag_to_idx.get(int(g), NEW)
        return assoc


# Shared base for GNN and JCBB
class GatedAssociator:
    """Common steps: pre-select candidates, test each pair individually against the chi-square gate,
    call the subclass's `_assign`, then decide what to do with unmatched measurements."""

    def __init__(self, p_gate: float = 0.99):
        self.d2_gate = chi2_gate(2, p_gate)          # individual-compatibility threshold
        self.last_ambiguity = float("nan")           # mean #gated candidates per measurement

    def __call__(self, slam: EKFSlam, scan: Scan) -> np.ndarray:
        m = len(scan.z)
        assoc = np.full(m, NEW, dtype=int)
        cands = candidate_landmarks(slam)
        if m == 0 or len(cands) == 0:
            self.last_ambiguity = float("nan") if m == 0 else 0.0
            return assoc
        D2 = individual_d2(slam, scan.z, cands)
        ic = D2 < self.d2_gate                        # (m, c) individually compatible?
        self.last_ambiguity = float(ic.sum(axis=1).mean())
        assoc = self._assign(slam, scan.z, cands, D2, ic)
        # Unmatched measurements: if it fit no existing landmark it is a new landmark; if it fit
        # some landmark but lost the competition it is ambiguous and is discarded (initialising
        # it would create a duplicate landmark).
        assoc[(assoc == NEW) & ic.any(axis=1)] = DISCARD
        return assoc

    def _assign(self, slam, z, cands, D2, ic) -> np.ndarray:
        """Return an int array (m,): the landmark index cands[k] (global index) for matched
        measurements and NEW for unmatched ones."""
        raise NotImplementedError


# Nearest neighbour (NN)
class NNAssociator(GatedAssociator):
    """Each measurement independently picks the gated landmark with the smallest Mahalanobis
    distance. If several measurements pick the same landmark only the closest keeps it; the
    others stay unmatched (and are discarded, since they fit something)."""

    def _assign(self, slam, z, cands, D2, ic):
        m = len(z)
        assoc = np.full(m, NEW, dtype=int)
        has = ic.any(axis=1)                                   # measurements with >=1 gated candidate
        pick = np.where(has, np.where(ic, D2, np.inf).argmin(axis=1), -1)
        for k in set(pick[has]):                               # each landmark that somebody picked
            rivals = np.where(pick == k)[0]                    # everybody who picked it
            winner = rivals[np.argmin(D2[rivals, k])]
            assoc[winner] = int(cands[k])
        return assoc


# Global nearest neighbour (GNN)
class GNNAssociator(GatedAssociator):
    def _assign(self, slam, z, cands, D2, ic):
        """One-to-one assignment minimising the total Mahalanobis cost (via Hungarian algorithm).
        Each measurement also gets a private dummy column ("new landmark") at cost equal to the gate
        value, so a real pair wins only when its D2 is below the gate. Pairs outside the gate and
        dummies of other measurements get a huge cost."""
        m = D2.shape[0]
        huge_cost = 1e9
        
        D2 = np.where(~ic, huge_cost, D2)
        
        dummy_costs = np.full((m, m), huge_cost)
        np.fill_diagonal(dummy_costs, self.d2_gate)
        D2 = np.hstack((D2, dummy_costs))
        row_index, col_index = linear_sum_assignment(D2)
        
        assignment = np.full(m, NEW, dtype=int)
        for i, k in zip(row_index, col_index):
            if k < len(cands) and D2[i, k] < self.d2_gate:
                assignment[i] = int(cands[k])
        return assignment


# Joint compatibility branch and bound (JCBB)
class JCBBAssociator(GatedAssociator):
    """JCBB (Neira & Tardos 2001): depth-first search of the interpretation tree for the largest
    set of pairings that is jointly compatible, ties broken by smallest joint D2. The search stops
    after `max_nodes` nodes per scan and keeps the best hypothesis found so far."""

    def __init__(self, p_gate: float = 0.99, p_joint: float = 0.99, max_nodes: int = 300,
                 order_by_ambiguity: bool = True, warm_start: bool = False):
        super().__init__(p_gate)
        self.order_by_ambiguity = order_by_ambiguity   # search unambiguous measurements first
        # warm_start=True is the JCBB-WS ablation: start from the GNN assignment (made jointly
        # compatible) and let the tree search try to improve on it.
        self.warm_start = warm_start
        self._gnn = GNNAssociator(p_gate)
        self.p_joint = p_joint
        self.max_nodes = max_nodes       # safety valve: cap search effort per scan
        self.nodes_last = 0

    # Helpers 
    def _joint_d2(self, pairs):
        """pairs: list of (i, k) = measurement i with candidate k. Returns (joint D2, degrees of freedom)."""
        zi = self.z[[i for i, _ in pairs]]
        js = [int(self.cands[k]) for _, k in pairs]
        nu, S, _, _ = self.slam.joint_innovation(zi, js)
        return float(nu @ np.linalg.solve(S, nu)), len(nu)

    def _jointly_compatible(self, pairs) -> bool:
        d2, dof = self._joint_d2(pairs)
        return d2 < chi2_gate(dof, self.p_joint)

    # Entry point
    def _assign(self, slam, z, cands, D2, ic):
        # Tree order matters once the node budget is hit: unambiguous measurements go first so that
        # the backtracking is spent on the decisions that are actually uncertain.
        order = (np.argsort(ic.sum(axis=1), kind="stable") if self.order_by_ambiguity
                 else np.arange(len(z)))
        self.slam, self.z, self.cands, self.D2, self.ic = slam, z[order], cands, D2[order], ic[order]
        self.best_pairs: list = []
        self.best_d2 = np.inf
        self.nodes = 0
        if self.warm_start:
            a0 = self._gnn._assign(slam, z, cands, D2, ic)            # original measurement order
            kmap = {int(j): k for k, j in enumerate(cands)}
            pairs0 = [(i, kmap[int(a0[order[i]])]) for i in range(len(order)) if a0[order[i]] >= 0]
            while pairs0 and not self._jointly_compatible(pairs0):    # drop the worst pair until compatible
                pairs0.remove(max(pairs0, key=lambda ik: self.D2[ik]))
            if pairs0:
                self.best_pairs, self.best_d2 = pairs0, self._joint_d2(pairs0)[0]
        self._search(0, [])
        self.nodes_last = self.nodes
        assoc = np.full(len(z), NEW, dtype=int)
        for i, k in self.best_pairs:
            assoc[order[i]] = int(cands[k])          # map back to the original measurement index
        return assoc

    # Interpretation-tree search
    def _search(self, i: int, pairs: list):
        """Level i of the tree decides measurement i; `pairs` holds the (measurement, candidate)
        choices for measurements 0..i-1. Updates self.best_pairs / self.best_d2."""
        self.nodes += 1
        if self.nodes > self.max_nodes:
            return                                   # out of budget: keep best-so-far
        m = len(self.z)

        # leaf: keep the hypothesis if it has more pairs, or equally many with a smaller joint D2
        if i == m:
            if len(pairs) > len(self.best_pairs):
                self.best_pairs = pairs.copy()
                self.best_d2, _ = self._joint_d2(pairs)
            elif len(pairs) == len(self.best_pairs):
                d2, _ = self._joint_d2(pairs)
                if d2 < self.best_d2:
                    self.best_pairs = pairs.copy()
                    self.best_d2 = d2
            return
        # bound: even pairing every remaining measurement could not beat the best, so prune
        remaining = m - i
        if len(pairs) + remaining < len(self.best_pairs):
            return
        # branch: each candidate that is individually compatible, unused, and jointly compatible
        # with the pairs so far, lowest D2 first (good hypotheses early make the bound bite sooner)
        candidates = np.where(self.ic[i])[0]
        candidates = [k for k in candidates if k not in [k for _, k in pairs]]
        candidates.sort(key=lambda k: self.D2[i, k])
        for k in candidates:
            if self._jointly_compatible(pairs + [(i, k)]):
                self._search(i + 1, pairs + [(i, k)])
        # "star" branch: leave measurement i unpaired
        self._search(i + 1, pairs)
