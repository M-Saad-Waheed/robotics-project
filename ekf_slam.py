"""
ekf_slam.py -- EKF-SLAM with a pluggable data-association step.

State layout:   mu = [x, y, theta, m1x, m1y, m2x, m2y, ...]     (dim = 3 + 2n)
                landmark j lives at indices 3+2j : 5+2j
                Sigma is the full (dim x dim) joint covariance.

Association codes (what an associator returns for each measurement in a scan):
    j >= 0   : match this measurement to landmark j
    NEW      : initialise a new landmark from this measurement
    DISCARD  : unusable, ignore this measurement

Classes: EKFSlam (the filter), SingleHypothesisFilter (filter + one associator) and
ConfirmingFilter (same, but with landmark confirmation). Run `python ekf_slam.py` to check our
analytic Jacobians against finite differences.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag

from simulator import SimConfig, Scan, motion_model, measurement_model, wrap_angle

NEW = -1
DISCARD = -2


# Jacobians
def numerical_jacobian(f, x, eps=1e-5, angle_out=()):
    """Central-difference Jacobian of f at x. `angle_out`: output indices that are
    angles, whose differences get wrapped (so +-pi jumps don't wreck the result)."""
    x = np.asarray(x, float)
    y0 = np.asarray(f(x))
    J = np.zeros((len(y0), len(x)))
    for k in range(len(x)):
        d = np.zeros_like(x)
        d[k] = eps
        diff = np.asarray(f(x + d)) - np.asarray(f(x - d))
        for a in angle_out:
            diff[a] = wrap_angle(diff[a])
        J[:, k] = diff / (2 * eps)
    return J


def motion_jacobians(pose, v, w, dt):
    """Jacobians of simulator.motion_model: G = d f / d pose (3x3), V = d f / d [v, w] (3x2).
    The commanded w is exactly 0 on straight segments, so that case needs its own limit formulas."""
    G = np.eye(3)
    V = np.zeros((3, 2))
    
    if abs(w) > 1e-6:  # arc case
        G[0, 2] = -v / w * np.cos(pose[2]) + v / w * np.cos(pose[2] + w * dt)
        G[1, 2] = -v / w * np.sin(pose[2]) + v / w * np.sin(pose[2] + w * dt)
        
        V[0, 0] = (-np.sin(pose[2]) + np.sin(pose[2] + w * dt)) / w
        V[0, 1] = v * (np.sin(pose[2]) - np.sin(pose[2] + w * dt)) / (w ** 2) + v * dt * np.cos(pose[2] + w * dt) / w
        V[1, 0] = (np.cos(pose[2]) - np.cos(pose[2] + w * dt)) / w
        V[1, 1] = -v * (np.cos(pose[2]) - np.cos(pose[2] + w * dt)) / (w ** 2) + v * dt *np.sin(pose[2] + w * dt) / w
        V[2, 1] = dt
    else:  # w is approximately zero, straight line motion
        G[0, 2] = -v * dt * np.sin(pose[2])
        G[1, 2] = v * dt * np.cos(pose[2])
        
        V[0, 0] = dt * np.cos(pose[2])
        V[1, 0] = dt * np.sin(pose[2])
        # the w-column does not vanish at w = 0; these are the limits of the arc formulas
        V[0, 1] = -0.5 * v * dt ** 2 * np.sin(pose[2])
        V[1, 1] = 0.5 * v * dt ** 2 * np.cos(pose[2])
        V[2, 1] = dt

    return G, V


def measurement_jacobian(pose, lm):
    # H = d h / d [x, y, theta, mx, my] (2x5) for the range-bearing model; row 0 is range, row 1 bearing.
    H = np.zeros((2, 5))
    dx = lm[0] - pose[0]
    dy = lm[1] - pose[1]
    r = np.sqrt(dx**2 + dy**2)
    H[0, 0] = -dx / r
    H[0, 1] = -dy / r
    H[0, 3] = dx / r
    H[0, 4] = dy / r
    
    H[1, 0] = dy / (r**2)
    H[1, 1] = -dx / (r**2)
    H[1, 2] = -1
    H[1, 3] = -dy / (r**2)
    H[1, 4] = dx / (r**2)
    return H


def check_jacobians():
    # Compare the analytic Jacobians with finite differences at random poses (also at w = 0).
    rng = np.random.default_rng(0)
    for _ in range(20):
        pose = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)])
        for w in (0.0, 0.7, -0.4):
            v, dt = 1.0, 0.2
            G, V = motion_jacobians(pose, v, w, dt)
            Gn = numerical_jacobian(lambda p: motion_model(p, v, w, dt), pose, angle_out=(2,))
            Vn = numerical_jacobian(lambda u: motion_model(pose, u[0], u[1], dt),
                                    np.array([v, w]), angle_out=(2,))
            assert np.allclose(G, Gn, atol=1e-4), f"G wrong at w={w}:\n{G}\nvs\n{Gn}"
            assert np.allclose(V, Vn, atol=1e-4), f"V wrong at w={w}:\n{V}\nvs\n{Vn}"
        lm = pose[:2] + rng.uniform(-4, 4, 2)
        H = measurement_jacobian(pose, lm)
        Hn = numerical_jacobian(lambda s: measurement_model(s[:3], s[3:]),
                                np.concatenate([pose, lm]), angle_out=(1,))
        assert np.allclose(H, Hn, atol=1e-4), f"H wrong:\n{H}\nvs\n{Hn}"
    print("Jacobian checks passed")


# The filter
class EKFSlam:
    # Joint EKF over the robot pose and all landmarks (see the state layout above).

    def __init__(self, cfg: SimConfig, pose0, q_scale: float = 1.0, r_scale: float = 1.0):
        self.cfg = cfg
        self.mu = np.array(pose0, dtype=float)
        self.Sigma = np.zeros((3, 3))                        # start pose is known
        # noise matrices come from the simulator config (the scales allow consistency tuning)
        self.Q = q_scale * np.diag([cfg.sigma_v ** 2, cfg.sigma_w ** 2])
        self.R = r_scale * np.diag([cfg.sigma_r ** 2, cfg.sigma_phi ** 2])
        self.lm_tags: list[int] = []   # true id of the measurement that created each landmark
                                       # (-1 = created from clutter). Used for scoring only.

    # Small accessors to make the state layout more readable
    @property
    def n_lm(self) -> int:
        return (len(self.mu) - 3) // 2

    @property
    def pose(self):
        return self.mu[:3]

    def lm_idx(self, j: int) -> slice:
        return slice(3 + 2 * j, 5 + 2 * j)

    def landmarks(self) -> np.ndarray:
        return self.mu[3:].reshape(-1, 2)

    def copy(self) -> "EKFSlam":
        new = EKFSlam.__new__(EKFSlam)
        new.cfg, new.Q, new.R = self.cfg, self.Q, self.R
        new.mu, new.Sigma = self.mu.copy(), self.Sigma.copy()
        new.lm_tags = list(self.lm_tags)
        return new

    # Prediction step
    def predict(self, u):
        """Propagate pose mean and the pose rows/cols of Sigma. Landmarks don't move,
        so only the pose block and the pose-landmark cross terms change."""
        v, w = u
        dt = self.cfg.dt
        G, V = motion_jacobians(self.mu[:3], v, w, dt)
        self.mu[:3] = motion_model(self.mu[:3], v, w, dt)
        S = self.Sigma
        S[:3, :3] = G @ S[:3, :3] @ G.T + V @ self.Q @ V.T
        S[:3, 3:] = G @ S[:3, 3:]
        S[3:, :3] = S[:3, 3:].T

    # New landmark initialisation
    def init_landmark(self, z, tag: int) -> int:
        """Add a landmark observed as z = [range, bearing] from the current pose estimate.
        It is a function of the pose and the measurement, so its covariance and its cross-covariance
        with every existing state element both go through the pose (Jacobians Gx and Gz)."""
        
        # l = g(pose, z) = pose_xy + r [cos(theta+phi), sin(theta+phi)]
        r, a = z[0], self.mu[2] + z[1]
        mu_l = np.array([self.mu[0] + r * np.cos(a), self.mu[1] + r * np.sin(a)])
        Gx = np.array([[1.0, 0.0, -r * np.sin(a)],
                       [0.0, 1.0,  r * np.cos(a)]])        # dg/dpose  (2x3)
        Gz = np.array([[np.cos(a), -r * np.sin(a)],
                       [np.sin(a),  r * np.cos(a)]])       # dg/dz     (2x2)
        S_ll = Gx @ self.Sigma[:3, :3] @ Gx.T + Gz @ self.R @ Gz.T
        S_xl = self.Sigma[:, :3] @ Gx.T                    # correlation with all existing state via the pose
        return self._append_landmark(mu_l, S_ll, S_xl, tag)

    def _append_landmark(self, mu_l, S_ll, S_xl, tag) -> int:
        dim = len(self.mu)
        self.mu = np.concatenate([self.mu, mu_l])
        S = np.zeros((dim + 2, dim + 2))
        S[:dim, :dim] = self.Sigma
        S[:dim, dim:] = S_xl
        S[dim:, :dim] = np.asarray(S_xl).T
        S[dim:, dim:] = S_ll
        self.Sigma = S
        self.lm_tags.append(int(tag))
        return self.n_lm - 1

    def remove_landmark(self, j: int):
        # Marginalise landmark j out of the state (exact for a Gaussian: drop its mean/cov rows and columns).
        keep = np.r_[0:3 + 2 * j, 5 + 2 * j:len(self.mu)]
        self.mu = self.mu[keep]
        self.Sigma = self.Sigma[np.ix_(keep, keep)]
        del self.lm_tags[j]

    # Joint innovation (used by the update and by JCBB)
    def joint_innovation(self, zs, js):
        """Stacked innovation for pairing measurement a with landmark js[a] (all js distinct).
        Returns (nu, S, H, idx): nu is innovations z - h(mu) with bearings wrapped, S is the joint covariance
        H Sigma H^T + blockdiag(R), H the Jacobian restricted to the involved state entries, and idx is
        those entries' indices. S has off-diagonal blocks because all pairs share the pose error;
        that coupling is what JCBB exploits. With one pair it is the ordinary single-pair innovation."""
        for a in range(len(js)):
            assert 0 <= js[a] < self.n_lm, f"landmark index {js[a]} out of range"
        m = len(zs)
        nu = np.zeros(2 * m)
        idx = np.array([0, 1, 2] + [3 + 2 * j + d for j in js for d in (0, 1)])
        H = np.zeros((2 * m, len(idx)))
        for a in range(m):
            j = js[a]
            lm = self.mu[self.lm_idx(j)]
            z_hat = measurement_model(self.mu[:3], lm)
            nu[2 * a:2 * a + 2] = zs[a] - z_hat
            nu[2 * a + 1] = wrap_angle(nu[2 * a + 1])
            H_a = measurement_jacobian(self.mu[:3], lm)
            H[2 * a:2 * a + 2, :3] = H_a[:, :3]
            H[2 * a:2 * a + 2, 3 + 2 * a:5 + 2 * a] = H_a[:, 3:]
        S = H @ self.Sigma[np.ix_(idx, idx)] @ H.T + block_diag(*[self.R] * m)
        return nu, S, H, idx

    # Update step: batch EKF update in Joseph form 
    def update(self, zs, js):
        """Update the whole state with all matched pairs at once (zs[a] <-> landmark js[a])."""
        if len(js) == 0:
            return
        assert len(set(js)) == len(js), "two measurements matched to one landmark"
        nu, S, H, idx = self.joint_innovation(zs, js)
        K = self.Sigma[:, idx] @ H.T @ np.linalg.inv(S)
        self.mu = self.mu + K @ nu
        self.mu[2] = wrap_angle(self.mu[2])
        # Joseph form (I-KH) Sigma (I-KH)^T + K R K^T; H is nonzero only in the columns `idx`,
        # so each product is cheap, but the result is identical to the dense formula.
        Rb = block_diag(*[self.R] * len(js))
        A = self.Sigma - K @ (H @ self.Sigma[idx, :])         # (I-KH) Sigma
        self.Sigma = A - (A[:, idx] @ H.T) @ K.T + (K @ Rb) @ K.T
        self.Sigma = 0.5 * (self.Sigma + self.Sigma.T)

    def apply(self, scan: Scan, assoc: np.ndarray):
        # Carry out an association: update the matched pairs, then initialise the NEW landmarks.
        matched = np.where(assoc >= 0)[0]
        if len(matched):
            self.update(scan.z[matched], [int(a) for a in assoc[matched]])
        for i in np.where(assoc == NEW)[0]:
            self.init_landmark(scan.z[i], int(scan.ids[i]))   # ids only stored as a scoring tag


class SingleHypothesisFilter:
    """EKF-SLAM + one associator (oracle / GNN / JCBB). Common interface with MHT:
    .predict(u), .step(scan) -> (assoc, tags_before), .best -> EKFSlam"""

    def __init__(self, slam: EKFSlam, associator):
        self.slam, self.associator = slam, associator

    @property
    def best(self) -> EKFSlam:
        return self.slam

    @property
    def ambiguity(self) -> float:
        return getattr(self.associator, "last_ambiguity", float("nan"))

    def predict(self, u):
        self.slam.predict(u)

    def step(self, scan: Scan):
        tags_before = list(self.slam.lm_tags)
        assoc = self.associator(self.slam, scan)    # associators only read scan.z
        self.slam.apply(scan, assoc)
        return assoc, tags_before


class ConfirmingFilter(SingleHypothesisFilter):
    """Single-hypothesis filter with landmark CONFIRMATION (a standard remedy for false alarms).

    A landmark created from a measurement is TENTATIVE. While tentative it takes part in gating
    (so a genuine landmark can be re-observed and matched) but a match does NOT update the pose or
    the map: it only counts as a hit. After `hits_needed` observations in total (creation counts
    as one) it becomes CONFIRMED, and from then on it is updated like any landmark (the confirming
    observation is used in that same update). A tentative landmark not confirmed within `max_age`
    steps of its creation is deleted (i.e., marginalised: its rows and columns are removed).
    Spurious detections almost never repeat at the same place, so ghosts are deleted unused."""

    def __init__(self, slam, associator, hits_needed: int = 2, max_age: int = 3):
        super().__init__(slam, associator)
        self.hits_needed, self.max_age = hits_needed, max_age
        self.hits: list[int] = []
        self.age: list[int] = []

    def step(self, scan: Scan):
        slam = self.slam
        tags_before = list(slam.lm_tags)
        assoc = self.associator(slam, scan)
        n_before = slam.n_lm
        assert len(self.hits) == n_before
        upd_i, upd_j = [], []
        for i in np.where(assoc >= 0)[0]:
            j = int(assoc[i])
            self.hits[j] += 1
            if self.hits[j] >= self.hits_needed:
                upd_i.append(i); upd_j.append(j)
        if upd_i:
            slam.update(scan.z[upd_i], upd_j)
        for i in np.where(assoc == NEW)[0]:
            slam.init_landmark(scan.z[i], int(scan.ids[i]))
            self.hits.append(1); self.age.append(0)
        self.age = [a + 1 for a in self.age[:n_before]] + self.age[n_before:]
        for j in range(n_before - 1, -1, -1):          # delete stale tentative landmarks (indices stay valid in reverse)
            if self.hits[j] < self.hits_needed and self.age[j] > self.max_age:
                slam.remove_landmark(j); del self.hits[j]; del self.age[j]
        return assoc, tags_before


if __name__ == "__main__":
    check_jacobians()
