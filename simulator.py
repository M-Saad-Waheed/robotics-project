"""
simulator.py -- 2D landmark world, robot and range-bearing sensor.

The simulator is open loop: the robot follows a scripted list of commands, so the trajectory
and all measurements are generated once per (seed, density) and every association method then
runs offline on the identical TrialData. That is what makes the comparison paired.

Conventions
  pose      = [x, y, theta]          world frame, theta in radians
  landmark  = [x, y]
  z         = [range, bearing]       bearing is relative to the robot heading
  poses[0]  = start (known); poses[t+1] = pose after applying controls[t]
  scans[t]  = what the robot sees from poses[t+1]

Run `python simulator.py` for a self-test and a picture of one trial (scene.png).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Wedge


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi). Works on scalars and arrays."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# Config
@dataclass(frozen=True)
class SimConfig:
    # room: square arena [-arena_half, arena_half]^2
    arena_half: float = 10.0
    # trajectory: rounded-square loop, repeated n_laps times (2nd lap = loop closures)
    dt: float = 0.2
    v: float = 1.0
    side: float = 12.0
    turn_steps: int = 10
    n_laps: int = 2
    # motion noise: std of noise added to the EXECUTED v and w (filter never sees it)
    sigma_v: float = 0.05
    sigma_w: float = 0.03
    # sensor
    max_range: float = 5.0
    fov: float = np.pi           # total field of view (forward-facing)
    sigma_r: float = 0.10
    sigma_phi: float = 0.02
    p_detect: float = 0.95       # analogue of z_max in the beam model (missed detections)
    clutter_rate: float = 0.2    # mean false alarms per scan (analogue of z_rand)
    # landmark layout. "uniform": one Poisson density over the whole arena (lam).
    # "patch": sparse background (bg_density) + a DENSE square patch (density lam) centred on
    # the east leg of the loop. The robot reaches the patch after a long stretch with few
    # landmarks, so pose uncertainty is large exactly where landmarks are packed together.
    layout: str = "uniform"
    bg_density: float = 0.03
    patch_half: float = 2.0      # half side of the dense patch (m)


def patch_rect(cfg: "SimConfig"):
    # (x0, x1, y0, y1) of the dense patch: centred on the middle of the loop's east leg.
    r = cfg.v * cfg.turn_steps * cfg.dt / (np.pi / 2)        # turning radius of the corners
    cx = cfg.side / 2 + r
    return cx - cfg.patch_half, cx + cfg.patch_half, -cfg.patch_half, cfg.patch_half


# Landmark densities (per m^2) for the uniform-layout baseline. The arena is 400 m^2, so
# 0.02 gives about 8 landmarks and 0.4 about 160.
LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]


# Data containers
@dataclass
class Scan:
    z: np.ndarray      # (m, 2) noisy [range, bearing], order shuffled
    ids: np.ndarray    # (m,) true landmark index, -1 for clutter  (GROUND TRUTH, never
                       #       give this to an association method; only for scoring)


@dataclass
class TrialData:
    cfg: SimConfig
    lam: float
    seed: int
    landmarks: np.ndarray   # (N, 2)
    poses: np.ndarray       # (T+1, 3) true poses
    controls: np.ndarray    # (T, 2) commands of [v, w]  (this is what the EKF gets)
    scans: list             # length T, list of Scan


# Motion and measurement models (shared with the EKF)
def motion_model(pose: np.ndarray, v: float, w: float, dt: float) -> np.ndarray:
    """Unicycle motion: constant speed v and turn rate w for dt seconds, using the exact
    circular arc solution (an Euler step would not close the loop). Returns the new pose."""
    if abs(w) < 1e-6:  # straight line case
        x_new = pose[0] + v * dt * np.cos(pose[2])
        y_new = pose[1] + v * dt * np.sin(pose[2])
        theta_new = pose[2]
    else:  # circular arc case
        constant = v / w
        x_new = pose[0] + constant * (np.sin(pose[2] + w * dt) - np.sin(pose[2]))
        y_new = pose[1] - constant * (np.cos(pose[2] + w * dt) - np.cos(pose[2]))
        theta_new = pose[2] + w * dt
        
    return np.array([x_new, y_new, wrap_angle(theta_new)])


def measurement_model(pose: np.ndarray, lm: np.ndarray) -> np.ndarray:
    # Noise-free range-bearing measurement h of landmark lm from pose, bearing wrapped to [-pi, pi).
    dx = lm[0] - pose[0]
    dy = lm[1] - pose[1]
    r = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx) - pose[2]
    return np.array([r, wrap_angle(theta)])


def make_rngs(seed: int):
    """Three independent random streams (world, motion noise, sensor noise) from one seed.
    Separate streams mean the same seed gives the same motion noise at every landmark density."""
    ss = np.random.SeedSequence(seed)
    rng_world = np.random.default_rng(ss.spawn(1)[0])
    rng_motion = np.random.default_rng(ss.spawn(1)[0])
    rng_sensor = np.random.default_rng(ss.spawn(1)[0])
    return rng_world, rng_motion, rng_sensor


# Trajectory, world, sensor
def _n_straight(cfg: SimConfig) -> int:
    return int(round(cfg.side / (cfg.v * cfg.dt)))


def lap_steps(cfg: SimConfig) -> int:
    # Number of time steps in one lap.
    return 4 * (_n_straight(cfg) + cfg.turn_steps)


def make_controls(cfg: SimConfig) -> np.ndarray:
    # Commanded [v, w] per step: straight side, quarter-turn (left), x4 per lap.
    w_turn = (np.pi / 2) / (cfg.turn_steps * cfg.dt)
    straight = np.tile([cfg.v, 0.0], (_n_straight(cfg), 1))
    turn = np.tile([cfg.v, w_turn], (cfg.turn_steps, 1))
    lap = np.tile(np.vstack([straight, turn]), (4, 1))
    return np.tile(lap, (cfg.n_laps, 1))


def start_pose(cfg: SimConfig) -> np.ndarray:
    # Start so the whole loop is centered in the arena.
    w_turn = (np.pi / 2) / (cfg.turn_steps * cfg.dt)
    r = cfg.v / w_turn
    return np.array([-cfg.side / 2, -(cfg.side + 2 * r) / 2, 0.0])


def sample_landmarks(lam: float, cfg: SimConfig, rng) -> np.ndarray:
    """Homogeneous Poisson process: N ~ Poisson(lam * area), positions uniform.
    layout="patch": background Poisson(bg_density) over the arena (drawn FIRST, so for a
    given seed the background is identical at every patch density) plus Poisson(lam) in the
    dense patch."""
    area = (2 * cfg.arena_half) ** 2
    if cfg.layout == "uniform":
        n = rng.poisson(lam * area)
        return rng.uniform(-cfg.arena_half, cfg.arena_half, size=(n, 2))
    n_bg = rng.poisson(cfg.bg_density * area)
    bg = rng.uniform(-cfg.arena_half, cfg.arena_half, size=(n_bg, 2))
    x0, x1, y0, y1 = patch_rect(cfg)
    n_p = rng.poisson(lam * (x1 - x0) * (y1 - y0))
    patch = np.column_stack([rng.uniform(x0, x1, n_p), rng.uniform(y0, y1, n_p)])
    return np.vstack([bg, patch])


def sense(pose: np.ndarray, landmarks: np.ndarray, cfg: SimConfig, rng) -> Scan:
    """One scan: detect landmarks in range/FOV w.p. p_detect, add noise, add clutter,
    then SHUFFLE (so measurement order leaks nothing about identity)."""
    zs, ids = [], []
    for j, lm in enumerate(landmarks):
        z = measurement_model(pose, lm)
        if z[0] <= cfg.max_range and abs(z[1]) <= cfg.fov / 2 and rng.random() < cfg.p_detect:
            noise = rng.standard_normal(2) * np.array([cfg.sigma_r, cfg.sigma_phi])
            zs.append([z[0] + noise[0], wrap_angle(z[1] + noise[1])])
            ids.append(j)
    for _ in range(rng.poisson(cfg.clutter_rate)):
        r = cfg.max_range * np.sqrt(rng.random())          # uniform over sector AREA
        phi = rng.uniform(-cfg.fov / 2, cfg.fov / 2)
        zs.append([r, phi])
        ids.append(-1)
    zs = np.array(zs).reshape(-1, 2)
    ids = np.array(ids, dtype=int)
    perm = rng.permutation(len(ids))
    return Scan(z=zs[perm], ids=ids[perm])


def simulate_trial(seed: int, lam: float, cfg: SimConfig = SimConfig()) -> TrialData:
    # Generate the world, the noisy trajectory and all scans for one (seed, density).
    rng_world, rng_motion, rng_sensor = make_rngs(seed)
    landmarks = sample_landmarks(lam, cfg, rng_world)
    controls = make_controls(cfg)
    T = len(controls)
    poses = np.zeros((T + 1, 3))
    poses[0] = start_pose(cfg)
    scans = []
    for t in range(T):
        v, w = controls[t]
        v_exec = v + cfg.sigma_v * rng_motion.standard_normal()
        w_exec = w + cfg.sigma_w * rng_motion.standard_normal()
        poses[t + 1] = motion_model(poses[t], v_exec, w_exec, cfg.dt)
        scans.append(sense(poses[t + 1], landmarks, cfg, rng_sensor))
    return TrialData(cfg, lam, seed, landmarks, poses, controls, scans)


def dead_reckon(td: TrialData) -> np.ndarray:
    # Integrate the commanded controls with no noise: what odometry alone would say.
    poses = np.zeros_like(td.poses)
    poses[0] = td.poses[0]
    for t, (v, w) in enumerate(td.controls):
        poses[t + 1] = motion_model(poses[t], v, w, td.cfg.dt)
    return poses


# Plots
def plot_scene(td: TrialData, ax=None, n_fov: int = 4, show_dead_reckon: bool = True):
    # Arena, landmarks, true path, dead-reckoned path, and sensor FOV at a few poses.
    ax = ax or plt.gca()
    h = td.cfg.arena_half
    ax.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fill=False, ec="k", lw=2))
    if td.cfg.layout == "patch":
        x0, x1, y0, y1 = patch_rect(td.cfg)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=True, fc="orange", alpha=0.15, ec="orange"))
    ax.plot(*td.landmarks.T, "k.", ms=5, label=f"landmarks (N={len(td.landmarks)})")
    ax.plot(*td.poses[:, :2].T, "C0-", lw=1.5, label="true path")
    if show_dead_reckon:
        dr = dead_reckon(td)
        ax.plot(*dr[:, :2].T, "C3--", lw=1.2, label="dead reckoning")
    T = len(td.controls)
    for t in np.linspace(0, T // td.cfg.n_laps, n_fov, endpoint=False).astype(int):
        x, y, th = td.poses[t]
        ax.add_patch(Wedge((x, y), td.cfg.max_range,
                           np.degrees(th - td.cfg.fov / 2), np.degrees(th + td.cfg.fov / 2),
                           color="C2", alpha=0.15))
    ax.set_aspect("equal")
    ax.set_xlim(-h - 1, h + 1)
    ax.set_ylim(-h - 1, h + 1)
    ax.set_title(f"lam={td.lam:g}/m^2, seed={td.seed}")
    ax.legend(loc="upper right", fontsize=8)
    return ax


# Self-test and demo
def self_test():
    cfg = SimConfig()

    # unit checks on the measurement model
    assert np.allclose(measurement_model(np.array([0, 0, 0.0]), np.array([3.0, 0])), [3, 0])
    assert np.allclose(measurement_model(np.array([0, 0, 0.0]), np.array([0, 2.0])), [2, np.pi / 2])
    assert np.allclose(measurement_model(np.array([0, 0, np.pi / 2]), np.array([0, 2.0])), [2, 0])

    # with all noise off, dead reckoning must equal truth, and each lap must close
    quiet = replace(cfg, sigma_v=0, sigma_w=0, sigma_r=0, sigma_phi=0, p_detect=1.0, clutter_rate=0)
    td = simulate_trial(0, 0.1, quiet)
    assert np.allclose(dead_reckon(td), td.poses), "dead reckoning != truth with zero noise"
    L = lap_steps(quiet)
    assert np.allclose(td.poses[L], td.poses[0], atol=1e-6), "loop does not close (Euler step?)"
    # noise-free scans must reproduce the ideal measurement of the true landmark
    s = td.scans[10]
    for z, j in zip(s.z, s.ids):
        assert np.allclose(z, measurement_model(td.poses[11], td.landmarks[j]))

    # reproducible, and the motion noise does not depend on the landmark density
    a, b, c = simulate_trial(5, 0.1, cfg), simulate_trial(5, 0.1, cfg), simulate_trial(5, 0.4, cfg)
    assert np.allclose(a.poses, b.poses) and np.allclose(a.poses, c.poses)
    assert not np.allclose(simulate_trial(6, 0.1, cfg).poses, a.poses)

    print("self-test passed")


if __name__ == "__main__":
    self_test()
    td = simulate_trial(1, 0.1, SimConfig())
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_scene(td, ax)
    fig.savefig("scene.png", dpi=150, bbox_inches="tight")
    print("saved scene.png")
