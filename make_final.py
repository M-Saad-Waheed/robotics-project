"""
make_final.py -- builds the paper's figures and tables from results/*.jsonl.

    python make_final.py     -> report/final/figures/*.pdf (+ .png previews),
                                report/final/tables/*.tex, report/final/key_numbers.txt

Methods are compared against GNN through PAIRED differences (same seed = same world and noise) with 95%
bootstrap intervals; rates use Wilson intervals. Diverged runs (peak error > 5 m) are censored at
5 m in RMSE statistics, never dropped or zero-filled. JCBB-WS appears only as an ablation row.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Wedge

from simulator import patch_rect, simulate_trial, dead_reckon
from sweeps import EXPERIMENTS

OUT = "report/final"
CENSOR = 5.0
STY = {"Oracle": dict(color="0.45", marker="x", ls="--"), "NN": dict(color="#E69F00", marker="s", ls="-"),
       "GNN": dict(color="#0072B2", marker="o", ls="-"), "JCBB": dict(color="#009E73", marker="^", ls="-"),
       "JCBB-WS": dict(color="#CC79A7", marker="v", ls="-"), "MHT": dict(color="#D55E00", marker="D", ls="-")}
MAIN = ["NN", "GNN", "JCBB", "MHT"]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "lines.linewidth": 1.4, "lines.markersize": 4.5,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight", "pdf.fonttype": 42,
                     "font.family": "serif", "mathtext.fontset": "cm", "axes.spines.top": False,
                     "axes.spines.right": False})


# data + stats
def load(exp):
    d = {}
    for l in open(f"results/{exp}.jsonl"):
        r = json.loads(l)
        d[(r["method"], r["cond"], r["seed"])] = r
    return d


def seeds_of(d, m, c):
    return sorted(s for (mm, cc, s) in d if mm == m and cc == c)


def get(d, m, c, s, metric):
    r = d[(m, c, s)]
    if metric == "acc": return r["assoc_acc"]
    if metric == "wrong": return r["wrong_match"]
    if metric == "div": return float(r["diverged"] > 0)
    if metric == "imp": return r["impostor_rate"]
    if metric == "runtime": return np.nan if r["diverged"] > 0 else r["runtime_ms"]
    if metric == "rmse": return max(r["pose_rmse_lap2"], CENSOR) if r["diverged"] > 0 else r["pose_rmse_lap2"]
    raise KeyError(metric)


def vec(d, m, c, metric, seeds=None):
    seeds = seeds_of(d, m, c) if seeds is None else seeds
    return np.array([get(d, m, c, s, metric) for s in seeds], float)


def boot(x, stat=np.mean, n=4000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3: return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return tuple(np.quantile(stat(x[idx], axis=1), [0.025, 0.975]))


def mean_ci(d, m, c, metric, seeds=None):
    x = vec(d, m, c, metric, seeds); x = x[~np.isnan(x)]
    if len(x) == 0: return np.nan, np.nan, np.nan, 0
    lo, hi = boot(x)
    return float(x.mean()), lo, hi, len(x)


def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan, np.nan
    p = k / n; den = 1 + z * z / n; ctr = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, ctr - h, ctr + h


def paired(d, a, b, c, metric):
    common = sorted(set(seeds_of(d, a, c)) & set(seeds_of(d, b, c)))
    diff = vec(d, a, c, metric, common) - vec(d, b, c, metric, common); diff = diff[~np.isnan(diff)]
    if len(diff) < 3: return np.nan, np.nan, np.nan, len(diff)
    lo, hi = boot(diff); return float(diff.mean()), lo, hi, len(diff)


def sig(lo, hi): return (lo > 0) or (hi < 0)


def bench():
    p = "results/runtime_bench.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def bench_ms(m, lam):
    v = bench().get(f"{m}|{lam}")
    return float(np.mean(v)) if v else np.nan


def pick_scene_seed(cfg):
    # Representative trial for the schematic: path stays inside the landmark field and visits the patch.
    from simulator import make_rngs, make_controls, start_pose, motion_model
    x0, x1, y0, y1 = patch_rect(cfg); c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); best = (1e9, 0)
    for sd in range(30):
        _, rm, _ = make_rngs(sd); P = start_pose(cfg).copy(); mx = 0.0; near = 0
        for v, w in make_controls(cfg):
            P = motion_model(P, v + cfg.sigma_v * rm.standard_normal(), w + cfg.sigma_w * rm.standard_normal(), cfg.dt)
            mx = max(mx, abs(P[0]), abs(P[1])); near += np.linalg.norm(P[:2] - c) < cfg.max_range
        if near >= 95 and mx < best[0]: best = (mx, sd)
    return best[1]


def save(fig, name):
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/figures/{name}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)


def imp_axis(d, nc):
    return np.array([np.nanmean([get(d, "Oracle", c, s, "imp") for s in seeds_of(d, "Oracle", c)]) for c in range(nc)])


# Shared plot helpers
def hollow(m): return "white" if m == "MHT" else STY[m]["color"]


def cat_axis(ax, labels, xlabel=None):
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.grid(axis="x", alpha=0)
    if xlabel: ax.set_xlabel(xlabel)


def patch_labels(dp):
    conds = EXPERIMENTS["patch"]["conds"]; imp = imp_axis(dp, len(conds))
    return [f"{c[0]:g}\n({r:.2f})" for c, r in zip(conds, imp)]


PATCH_XLABEL = "patch density (/m$^2$)   (impostor rate)"


def errbar(ax, x, est, lo, hi, m, **kw):
    est, lo, hi = map(np.asarray, (est, lo, hi)); st = STY[m]
    ax.errorbar(x, est, yerr=[est - lo, hi - est], color=st["color"], marker=st["marker"], ls=kw.pop("ls", "-"), lw=0.9,
                capsize=1.5, elinewidth=0.8, ms=3.6, mfc=hollow(m), mew=0.9, **kw)


def end_label(ax, x, y, text, m, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", color=STY[m]["color"], fontsize=6,
                va="center", annotation_clip=False)


# Figure 1: scenario
def draw_scene(ax, td, title):
    h = td.cfg.arena_half
    arena = Rectangle((-h, -h), 2 * h, 2 * h, fill=False, ec="k", lw=1.2); ax.add_patch(arena)
    x0, x1, y0, y1 = patch_rect(td.cfg)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#F0A030", alpha=0.18, ec="#F0A030", lw=0.8))
    ax.plot(*dead_reckon(td)[:, :2].T, color="0.55", ls="--", lw=0.9, label="odometry only")
    ax.plot(*td.poses[:, :2].T, color="#0072B2", lw=1.0, label="true path")
    ax.plot(*td.landmarks.T, "k.", ms=2.8, label="landmarks")
    ax.plot(*td.poses[0, :2], marker="^", color="#009E73", ms=6, ls="", label="start")
    T = len(td.controls); c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    t = T // td.cfg.n_laps + int(np.argmin(np.linalg.norm(td.poses[T // td.cfg.n_laps:T, :2] - c, axis=1)))
    px, py, th = td.poses[t]
    w = Wedge((px, py), td.cfg.max_range, np.degrees(th - td.cfg.fov / 2), np.degrees(th + td.cfg.fov / 2),
              color="#56B4E9", alpha=0.22, lw=0)
    ax.add_patch(w); w.set_clip_path(arena)            # the sensor cannot see outside the room
    ax.set_aspect("equal"); ax.set_xlim(-h - 1.5, h + 1.5); ax.set_ylim(-h - 1.5, h + 1.5)
    ax.set_title(title); ax.grid(False)
    ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])


def fig_scenario(dp):
    conds = EXPERIMENTS["patch"]["conds"]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.15), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    seed = pick_scene_seed(conds[0][2])
    for ax, ci, tag in ((axes[0], 0, "(a)"), (axes[1], 5, "(b)")):
        x, lam, cfg = conds[ci]
        draw_scene(ax, simulate_trial(seed, lam, cfg), f"{tag} density {x:g} / m$^2$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.34, -0.06), fontsize=6)
    ax = axes[2]; nc = len(conds)
    for ci in range(nc):
        v = vec(dp, "Oracle", ci, "imp")
        ax.plot(ci + np.linspace(-0.25, 0.25, len(v)), v, ".", color="0.75", ms=2.5)
    est = [mean_ci(dp, "Oracle", c, "imp") for c in range(nc)]
    ax.errorbar(range(nc), [e[0] for e in est], yerr=[[e[0] - e[1] for e in est], [e[2] - e[0] for e in est]],
                color="k", marker="o", ms=3.5, capsize=2, lw=1)
    cat_axis(ax, [f"{c[0]:g}" for c in conds], "patch density (/m$^2$)")
    ax.set_ylabel("impostor rate"); ax.set_title("(c) difficulty control"); ax.set_ylim(0, 0.85)
    fig.tight_layout(); save(fig, "fig1_scenario")


# Figure 2: accuracy vs ambiguity
def fig_accuracy(dp):
    nc = len(EXPERIMENTS["patch"]["conds"]); labels = patch_labels(dp); x = np.arange(nc)
    fig = plt.figure(figsize=(5.5, 3.45)); gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.68, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(x, [1] * nc, color="0.45", ls="--", lw=1)
    end_label(ax, nc - 1, 1.0, "oracle", "Oracle")
    ends = {}
    for m in MAIN:
        a = [mean_ci(dp, m, c, "acc") for c in range(nc)]
        errbar(ax, x, [e[0] for e in a], [e[1] for e in a], [e[2] for e in a], m)
        ends[m] = a[-1][0]
    # direct labels at the right edge, nudged apart
    ys = sorted(ends.items(), key=lambda kv: kv[1]); last = -9
    for m, y in ys:
        yy = max(y, last + 0.035); last = yy
        end_label(ax, nc - 1 + 0.06, yy, m, m)
    ax.set_ylim(0.45, 1.04); ax.set_ylabel("association accuracy"); ax.set_xlim(-0.4, nc - 1 + 0.65)
    cat_axis(ax, labels, PATCH_XLABEL); ax.set_xlim(-0.4, nc - 1 + 0.65)
    ax.set_title("(a) accuracy falls with ambiguity; mean and 95% CI")
    first = None
    for k, m in enumerate(["NN", "JCBB", "MHT"]):
        a2 = fig.add_subplot(gs[1, k], sharey=first); first = first or a2
        r = [paired(dp, m, "GNN", c, "acc") for c in range(nc)]
        errbar(a2, x, [e[0] for e in r], [e[1] for e in r], [e[2] for e in r], m)
        a2.axhline(0, color="k", lw=0.8)
        cat_axis(a2, [f"{c[0]:g}" for c in EXPERIMENTS["patch"]["conds"]], "patch density" if k == 1 else None)
        a2.set_title(f"({'bcd'[k]}) {m} $-$ GNN", color=STY[m]["color"])
        if k == 0: a2.set_ylabel(r"$\Delta$ accuracy (paired)")
        else: plt.setp(a2.get_yticklabels(), visible=False)
    save(fig, "fig2_accuracy")


# Figure 3: cost and pose error
def fig_cost_pose(dp):
    nc = len(EXPERIMENTS["patch"]["conds"]); x = np.arange(nc)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), gridspec_kw=dict(width_ratios=[1, 1.45]))
    ax = axes[0]; dens = [0.25, 1.0, 4.0]; xs = np.arange(3)
    for m in MAIN:
        v = [bench_ms(m, l) for l in dens]
        ax.plot(xs, v, color=STY[m]["color"], marker=STY[m]["marker"], mfc=hollow(m), ms=4)
    for m, dy in (("MHT", 0), ("JCBB", 0), ("GNN", 4), ("NN", -4)):
        end_label(ax, 2.05, bench_ms(m, 4.0), m, m, dy)
    ax.set_yscale("log"); ax.set_xlim(-0.3, 2.9); cat_axis(ax, [f"{d:g}" for d in dens], "patch density (/m$^2$)"); ax.set_xlim(-0.3, 2.9)
    ax.set_ylabel("runtime (ms / step, log scale)"); ax.set_title("(a) cost per step"); ax.minorticks_off()
    ax = axes[1]
    for k, m in enumerate(["NN", "JCBB", "MHT"]):
        r = [paired(dp, m, "GNN", c, "rmse") for c in range(nc)]
        errbar(ax, x + (k - 1) * 0.24, [e[0] for e in r], [e[1] for e in r], [e[2] for e in r], m, ls="none", label=m)
    ax.axhline(0, color="k", lw=0.8)
    cat_axis(ax, [f"{c[0]:g}" for c in EXPERIMENTS["patch"]["conds"]], "patch density (/m$^2$)")
    ax.set_ylabel(r"$\Delta$ lap-2 RMSE vs GNN (m)"); ax.set_title("(b) pose error: no method differs from GNN")
    ax.set_ylim(-1.0, 0.85); ax.legend(frameon=False, ncol=3, loc="lower left", handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(); save(fig, "fig3_cost_pose")


# Figure 4: false alarms
def fig_clutter(dc):
    conds = EXPERIMENTS["clutter"]["conds"]; nc = len(conds); x = np.arange(nc)
    labels = [f"{c[0]:g}" for c in conds]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5))
    ax = axes[0]
    ax.plot(x, [0] * nc, color="0.45", ls="--", lw=1)
    for k, m in enumerate(MAIN):
        est, lo, hi = [], [], []
        for c in range(nc):
            v = vec(dc, m, c, "div"); p, l, h = wilson(int(v.sum()), len(v)); est.append(p); lo.append(l); hi.append(h)
        errbar(ax, x + (k - 1.5) * 0.16, est, lo, hi, m, ls="none", label=m)
    ax.text(nc - 1.4, 0.02, "oracle: 0", color="0.4", fontsize=6)
    cat_axis(ax, labels, "false alarms per scan"); ax.set_ylabel("fraction of trials diverged")
    ax.set_title("(a) divergence; Wilson 95% CI"); ax.set_ylim(-0.03, 0.8)
    ax.legend(frameon=False, ncol=2, loc="upper left", handletextpad=0.2, columnspacing=0.8)
    ax = axes[1]
    for k, m in enumerate(MAIN):
        r = [mean_ci(dc, m, c, "acc") for c in range(nc)]
        errbar(ax, x + (k - 1.5) * 0.16, [e[0] for e in r], [e[1] for e in r], [e[2] for e in r], m, ls="none")
    cat_axis(ax, labels, "false alarms per scan"); ax.set_ylabel("association accuracy"); ax.set_title("(b) accuracy; 95% CI")
    fig.tight_layout(); save(fig, "fig4_clutter")


# Appendix figure: drift
def fig_drift(dd):
    conds = EXPERIMENTS["drift"]["conds"]; nc = len(conds); x = np.arange(nc)
    labels = [f"{c[0]:g}" for c in conds]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5))
    for ax in axes: ax.axvspan(2.5, 4.5, color="0.9", lw=0, zorder=0)
    ax = axes[0]
    for k, m in enumerate(MAIN):
        r = [mean_ci(dd, m, c, "acc") for c in range(nc)]
        errbar(ax, x + (k - 1.5) * 0.16, [e[0] for e in r], [e[1] for e in r], [e[2] for e in r], m, ls="none", label=m)
    cat_axis(ax, labels, r"heading noise $\sigma_\omega$ (rad/s)"); ax.set_ylabel("association accuracy")
    ax.legend(frameon=False, ncol=2, loc="lower left", handletextpad=0.2, columnspacing=0.8); ax.set_title("(a) accuracy; 95% CI")
    ax = axes[1]
    for k, m in enumerate(["Oracle"] + MAIN):
        est, lo, hi = [], [], []
        for c in range(nc):
            v = vec(dd, m, c, "div"); p, l, h = wilson(int(v.sum()), len(v)); est.append(p); lo.append(l); hi.append(h)
        errbar(ax, x + (k - 2) * 0.14, est, lo, hi, m, ls="none")
    cat_axis(ax, labels, r"heading noise $\sigma_\omega$ (rad/s)"); ax.set_ylabel("fraction of trials diverged")
    ax.set_title("(b) divergence (grey x: oracle)"); ax.set_ylim(-0.03, 0.75)
    ax.text(3.5, 0.72, "robot may leave\nlandmark field", fontsize=6, ha="center", va="top", color="0.35")
    fig.tight_layout(); save(fig, "figA_drift")


# Tables
def pm(est, lo, hi, d=2, k=1):
    if np.isnan(est): return "--"
    hw = 0 if np.isnan(lo) else (hi - lo) / 2 * k
    return f"{est * k:.{d}f}$\\pm${hw:.{d}f}"


def write(name, txt):
    os.makedirs(f"{OUT}/tables", exist_ok=True)
    open(f"{OUT}/tables/{name}", "w").write(txt + "\n")


def tab_patch_main(dp):
    conds = EXPERIMENTS["patch"]["conds"]; idx = [0, 2, 5]
    L = ["\\begin{tabular}{llccccc}", "\\toprule",
         "Patch density & Method & Accuracy & Wrong-match & Diverged (\\%) & RMSE$_2$ (m) & ms/step$^\\ddagger$ \\\\", "\\midrule"]
    for gi, c in enumerate(idx):
        imp = np.nanmean(vec(dp, "Oracle", c, "imp"))
        rows = {}
        for m in ["Oracle", "NN", "GNN", "JCBB", "MHT", "JCBB-WS"]:
            rows[m] = dict(acc=mean_ci(dp, m, c, "acc"), wrong=mean_ci(dp, m, c, "wrong"), rmse=mean_ci(dp, m, c, "rmse"),
                           ms=(bench_ms(m, conds[c][0]), 0, 0, 0), div=wilson(int(vec(dp, m, c, "div").sum()), len(vec(dp, m, c, "div"))))
        best = {k: (max if k == "acc" else min)([m for m in MAIN], key=lambda m: rows[m][k][0]) for k in ("acc", "wrong", "rmse", "div")}
        for mi, m in enumerate(["Oracle", "NN", "GNN", "JCBB", "MHT", "JCBB-WS"]):
            r = rows[m]; name = {"JCBB-WS": "JCBB-WS (ablation)", "MHT": "MHT$^\\dagger$"}.get(m, m)
            first = f"{conds[c][0]:g} (imp.\\ {imp:.2f})" if mi == 0 else ""
            cells = [first, name]
            for k, d_ in (("acc", 2), ("wrong", 2)):
                s = "--" if m == "Oracle" else pm(*r[k][:3], d=d_)
                cells.append("\\textbf{" + s + "}" if best.get(k) == m else s)
            s = f"{100 * r['div'][0]:.0f}"; cells.append("\\textbf{" + s + "}" if best["div"] == m else s)
            s = pm(*r["rmse"][:3]); cells.append("\\textbf{" + s + "}" if best["rmse"] == m else s)
            cells.append("--" if np.isnan(r["ms"][0]) else f"{r['ms'][0]:.1f}")
            L.append(" & ".join(cells) + " \\\\")
        if gi < len(idx) - 1: L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_patch_main.tex", "\n".join(L))


def tab_patch_paired(dp):
    conds = EXPERIMENTS["patch"]["conds"]; nc = len(conds)
    for metric, d_, name in (("acc", 3, "acc"), ("rmse", 2, "rmse")):
        ms = ["NN", "JCBB", "JCBB-WS", "MHT"]
        L = ["\\begin{tabular}{l" + "c" * len(ms) + "}", "\\toprule", "Patch density & " + " & ".join(f"{m}$-$GNN" for m in ms) + " \\\\", "\\midrule"]
        for c in range(nc):
            cells = [f"{conds[c][0]:g}"]
            for m in ms:
                e, lo, hi, n = paired(dp, m, "GNN", c, metric)
                cells.append("--" if np.isnan(e) else f"{e:+.{d_}f} [{lo:+.{d_}f}, {hi:+.{d_}f}]" + ("$^{*}$" if sig(lo, hi) else ""))
            L.append(" & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        write(f"tab_patch_paired_{name}.tex", "\n".join(L))


def paired_nd(d, a, b, c, metric):
    # Paired difference restricted to seeds on which NEITHER method diverged (no censoring needed).
    common = [s for s in sorted(set(seeds_of(d, a, c)) & set(seeds_of(d, b, c)))
              if d[(a, c, s)]["diverged"] == 0 and d[(b, c, s)]["diverged"] == 0]
    diff = np.array([get(d, a, c, s, metric) - get(d, b, c, s, metric) for s in common])
    if len(diff) < 3: return np.nan, np.nan, np.nan, len(diff)
    lo, hi = boot(diff); return float(diff.mean()), lo, hi, len(diff)


def tab_rmse_nodiv(dp):
    conds = EXPERIMENTS["patch"]["conds"]; ms = ["NN", "JCBB", "MHT"]
    L = ["\\begin{tabular}{l" + "c" * len(ms) + "}", "\\toprule", "Patch density & " + " & ".join(f"{m}$-$GNN" for m in ms) + " \\\\", "\\midrule"]
    nsig = 0
    for c in range(len(conds)):
        cells = [f"{conds[c][0]:g}"]
        for m in ms:
            e, lo, hi, n = paired_nd(dp, m, "GNN", c, "rmse")
            nsig += int(sig(lo, hi))
            cells.append("--" if np.isnan(e) else f"{e:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("$^{*}$" if sig(lo, hi) else "") + f" ({n})")
        L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_patch_rmse_nodiv.tex", "\n".join(L))
    return nsig


def tab_confirm(dc):
    p = "results/confirm.jsonl"
    if not os.path.exists(p): return
    dcf = {}
    for l in open(p):
        r = json.loads(l); dcf[(r["method"], r["cond"], r["seed"])] = r
    conds = EXPERIMENTS["clutter"]["conds"]
    L = ["\\begin{tabular}{llccc}", "\\toprule", "False alarms/scan & Method & Diverged (\\%) & Accuracy & False matches/run \\\\", "\\midrule"]
    for c in range(len(conds)):
        for mi, (m, d) in enumerate([("NN", dc), ("NN-C", dcf), ("GNN", dc), ("GNN-C", dcf)]):
            seeds = [s for s in seeds_of(d, m, c)]
            v = np.array([float(d[(m, c, s)]["diverged"] > 0) for s in seeds]); p_, lo, hi = wilson(int(v.sum()), len(v))
            acc = mean_ci(d, m, c, "acc")
            fm = np.mean([d[(m, c, s)]["false_match"] for s in seeds])
            cells = [f"{conds[c][0]:g}" if mi == 0 else "", m,
                     f"{100 * p_:.0f} [{max(0.0, 100 * lo):.0f}, {100 * hi:.0f}]", pm(*acc[:3]), f"{fm:.1f}"]
            L.append(" & ".join(cells) + " \\\\")
        if c < len(conds) - 1: L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_confirm.tex", "\n".join(L))


def tab_clutter(dc):
    conds = EXPERIMENTS["clutter"]["conds"]
    L = ["\\begin{tabular}{llccc}", "\\toprule", "False alarms/scan & Method & Diverged (\\%) & Accuracy & RMSE$_2$ (m) \\\\", "\\midrule"]
    ms = ["Oracle", "NN", "GNN", "JCBB", "MHT"]
    for c in range(len(conds)):
        for mi, m in enumerate(ms):
            v = vec(dc, m, c, "div"); p, lo, hi = wilson(int(v.sum()), len(v))
            cells = [f"{conds[c][0]:g}" if mi == 0 else "", m + ("$^{\\dagger}$" if m == "MHT" else ""),
                     f"{100 * p:.0f} [{max(0.0, 100 * lo):.0f}, {100 * hi:.0f}]", "--" if m == "Oracle" else pm(*mean_ci(dc, m, c, "acc")[:3]),
                     pm(*mean_ci(dc, m, c, "rmse")[:3])]
            L.append(" & ".join(cells) + " \\\\")
        if c < len(conds) - 1: L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_clutter.tex", "\n".join(L))


# Headline numbers
def key_numbers(dp, dc, dd, du):
    out = []
    nc = len(EXPERIMENTS["patch"]["conds"]); xs = imp_axis(dp, nc)
    out.append(f"seeds: patch {len(seeds_of(dp,'GNN',0))} (MHT {len(seeds_of(dp,'MHT',0))}); clutter {len(seeds_of(dc,'GNN',0))} (MHT {len(seeds_of(dc,'MHT',0))}); "
               f"drift {len(seeds_of(dd,'GNN',0))} (MHT {len(seeds_of(dd,'MHT',0))}); uniform {len(seeds_of(du,'GNN',0))} (no MHT)")
    out.append("oracle impostor rate per patch density: " + ", ".join(f"{c[0]:g}:{x:.2f}" for c, x in zip(EXPERIMENTS['patch']['conds'], xs)))
    for m in ["Oracle"] + MAIN:
        a = [mean_ci(dp, m, c, "acc")[0] for c in range(nc)]
        out.append(f"patch accuracy {m:6s}: " + " ".join(f"{v:.3f}" for v in a))
    for m, tag in (("NN", "NN-GNN"), ("JCBB", "JCBB-GNN"), ("JCBB-WS", "JCBB-WS-GNN"), ("MHT", "MHT-GNN")):
        for metric, name in (("acc", "accuracy"), ("rmse", "lap-2 RMSE (censored)")):
            r = [paired(dp, m, "GNN", c, metric) for c in range(nc)]
            nsig = sum(sig(x[1], x[2]) for x in r if not np.isnan(x[0]))
            out.append(f"patch paired {tag:12s} {name:22s}: " + " ".join(f"{x[0]:+.3f}{'*' if sig(x[1], x[2]) else ' '}" for x in r) + f"   ({nsig}/{nc} CIs exclude 0)")
    out.append("clutter divergence (NN/GNN/JCBB/MHT per false-alarm rate): " + " | ".join(
        f"{c[0]:g}: " + "/".join(f"{100*np.mean(vec(dc, m, i, 'div')):.0f}" for m in ['NN', 'GNN', 'JCBB', 'MHT']) for i, c in enumerate(EXPERIMENTS['clutter']['conds'])))
    out.append("single-thread runtime ms/step (density 0.25 / 1 / 4): " + "; ".join(f"{m} " + " / ".join(f"{bench_ms(m, l):.1f}" for l in (0.25, 1.0, 4.0)) for m in MAIN))
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/key_numbers.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    dp, dc, dd, du = load("patch"), load("clutter"), load("drift"), load("uniform")
    fig_scenario(dp); fig_accuracy(dp); fig_cost_pose(dp); fig_clutter(dc); fig_drift(dd)
    tab_patch_main(dp); tab_patch_paired(dp); tab_clutter(dc); tab_confirm(dc); nnd = tab_rmse_nodiv(dp)
    print(f'non-diverged-only paired RMSE: {nnd}/18 intervals exclude 0')
    key_numbers(dp, dc, dd, du)


if __name__ == "__main__":
    main()
