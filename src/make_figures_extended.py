"""
make_figures_extended.py -- SIX additional publication-grade figures (Fig6-Fig11)
for the ERT dip-resolution / discriminability theory paper, in the SAME style as
make_figures.py.  Reuses the validated forward / CRB / Monte-Carlo builders from the
four probes (vcrb_dip_resolution, vcrb_multiparam, monte_carlo_realized,
geo_synthetic_benchmark) -- NO new physics.

Run:
  cd /Users/choejeonghun/RP/Geophysics_Theory
  PYTHONPATH=/Users/choejeonghun/RP python3 make_figures_extended.py

Outputs 300-dpi PNGs into ./figures/ ; caches expensive arrays to ./*.npz .
"""
import warnings; warnings.filterwarnings("ignore")
import sys, time
from pathlib import Path
import numpy as np
from scipy.stats import norm, chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                # for geo_* + RESIS_Pro
FIGDIR = HERE / "figures"; FIGDIR.mkdir(exist_ok=True)

from forward_models import (make_survey_mesh, cell_grids,
                                     add_dipping_band)
from RESIS_Pro import ForwardSolver

from vcrb_dip_resolution import build_model, forward_log as fwd_dip, profiled_quadratic
from vcrb_multiparam import build_lnrho, forward_log as fwd_mp

# ----------------------------------------------------------------------------
# GLOBAL STYLE (identical to make_figures.py)
# ----------------------------------------------------------------------------
TOL = {
    "blue":   "#4477AA", "cyan":  "#66CCEE", "green": "#228833",
    "yellow": "#CCBB44", "red":   "#EE6677", "purple": "#AA3377",
    "grey":   "#BBBBBB",
}
FAMILY_COLOR = {
    "clean_dipping_layer":   TOL["blue"],
    "covered_dipping_layer": TOL["cyan"],
    "dipping_groundwater":   TOL["green"],
    "conductive_fault_zone": TOL["red"],
    "dipping_basement":      TOL["purple"],
}
FAMILY_LABEL = {
    "clean_dipping_layer":   "clean dipping layer",
    "covered_dipping_layer": "covered dipping layer",
    "dipping_groundwater":   "dipping groundwater",
    "conductive_fault_zone": "conductive fault zone",
    "dipping_basement":      "dipping basement",
}

rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300,
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
    "legend.fontsize": 9, "legend.frameon": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.axisbelow": True, "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

NOISE_FLOOR = 0.001
SIGMA = 0.03
REF_NOISE = 0.03
DELTA = 1.0
PE_TARGET = 0.05
TAU = 2.0 * norm.ppf(1 - PE_TARGET)
NOISE_LEVELS = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.10])

# four families used throughout the extended figures
FAMILIES4 = ["clean_dipping_layer", "dipping_groundwater",
             "conductive_fault_zone", "dipping_basement"]

# base multiparam dicts (from vcrb_multiparam / monte_carlo_realized)
FAM = {
    "clean_dipping_layer":   dict(dip=25, x0=30, z0=2,  thick=5, lc=0.0),
    "dipping_groundwater":   dict(dip=20, x0=35, z0=5,  thick=4, lc=0.0),
    "conductive_fault_zone": dict(dip=45, x0=38, z0=1.5, width=5, lc=0.0),
    "dipping_basement":      dict(dip=30, x0=30, z0=8,  lc=np.log(1500.0/180.0)),
}
# nuisance perturbation (the unmodeled thickness/width/depth + contrast error)
PERT = {
    "clean_dipping_layer":   dict(thick=+1.5, lc=+0.10),
    "dipping_groundwater":   dict(thick=+1.5, lc=+0.10),
    "conductive_fault_zone": dict(width=+1.5, lc=+0.10),
    "dipping_basement":      dict(z0=+1.5, lc=+0.10),
}
# which nuisance is the "thickness-like" sweep knob per family
SWEEP_KEY = {"clean_dipping_layer": "thick", "dipping_groundwater": "thick",
             "conductive_fault_zone": "width", "dipping_basement": "z0"}
BASE_DIP = {"clean_dipping_layer": 25, "dipping_groundwater": 20,
            "conductive_fault_zone": 45, "dipping_basement": 30}


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _survey_mesh():
    return make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)


def pquad(r):
    n = len(r); return float(r @ r - r.sum() ** 2 / n)


def fit_dip(d, g_grid, dips):
    z = np.array([pquad(d - g_grid[k]) for k in range(len(dips))])
    k = int(np.argmin(z))
    if 0 < k < len(dips) - 1:
        y0, y1, y2 = z[k-1], z[k], z[k+1]; denom = (y0 - 2*y1 + y2)
        dk = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        th = dips[k] + dk * (dips[1] - dips[0]); zmin = y1 - 0.25*(y0-y2)*dk
    else:
        th, zmin = dips[k], z[k]
    return th, zmin


# ============================================================================
# Fig 6 -- dip sensitivity kernels (small multiples, all four families)
# ============================================================================
def fig6_kernels():
    survey, mesh = _survey_mesh()
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    xm = np.array([m["x"] for m in survey.measurements])
    nl = np.array([m["n"] for m in survey.measurements])

    Js = {}
    for fam in FAMILIES4:
        th = BASE_DIP[fam]
        g_p, _ = fwd_dip(build_model(fam, th + DELTA, mesh, wd), survey, mesh)
        g_m, _ = fwd_dip(build_model(fam, th - DELTA, mesh, wd), survey, mesh)
        Js[fam] = (g_p - g_m) / (2 * DELTA)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True, sharey=True)
    last_sc = None
    for ax, fam in zip(axes.ravel(), FAMILIES4):
        J = Js[fam]
        vmax = np.percentile(np.abs(J), 99)
        last_sc = ax.scatter(xm, nl, c=J, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                             s=70, marker="s", edgecolors="0.25", linewidths=0.3)
        ax.set_title(f"{FAMILY_LABEL[fam]}  ({BASE_DIP[fam]}" + r"$\,$deg)",
                     color=FAMILY_COLOR[fam])
        ax.set_yticks(sorted(set(nl)))
        ax.invert_yaxis(); ax.grid(alpha=0.25); despine(ax)
        cb = fig.colorbar(last_sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(r"$\partial \ln\rho_a/\partial\theta$ (/deg)", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("electrode position  x (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"dipole level  $n$")
    fig.suptitle(r"Dip sensitivity kernel  $\partial g/\partial\theta$  per structural family"
                 "\n(symmetric RdBu_r; dip information is distributed differently per structure)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIGDIR / "Fig6_kernels.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


# ============================================================================
# Fig 7 -- differentiability: hard vs smooth dip Jacobian + FD linearity
# ============================================================================
def _build_hard(fam, dip, mesh):
    """HARD cell-masked clean dipping layer (staircased in dip)."""
    rho = np.full(mesh.n_cells, 500.0, dtype=float)
    # geometry matches build_model clean: x0=30, z0=2, thick=5, value=45
    add_dipping_band(rho, mesh, dip, x0=30, z0=2, thickness=5, value=45.0)
    return rho


def fig7_differentiability():
    survey, mesh = _survey_mesh()
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    fam = "clean_dipping_layer"; th = BASE_DIP[fam]

    # (a) hard vs smooth Jacobian over data index (central diff at DELTA=1)
    def J_smooth(d):
        gp, _ = fwd_dip(build_model(fam, th + d, mesh, wd), survey, mesh)
        gm, _ = fwd_dip(build_model(fam, th - d, mesh, wd), survey, mesh)
        return (gp - gm) / (2 * d)

    def J_hard(d):
        rp = _build_hard(fam, th + d, mesh); rm = _build_hard(fam, th - d, mesh)
        gp = np.log(np.maximum(ForwardSolver(mesh, rp).compute_data(
            survey, callback=lambda a, b: None), 1e-6))
        gm = np.log(np.maximum(ForwardSolver(mesh, rm).compute_data(
            survey, callback=lambda a, b: None), 1e-6))
        return (gp - gm) / (2 * d)

    cache = HERE / "fig7_jacobians.npz"
    deltas = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    if cache.exists():
        z = np.load(cache)
        Js_smooth = z["Js_smooth"]; Jh = z["Jh"]; Js = z["Js"]
        lin_smooth = z["lin_smooth"]; lin_hard = z["lin_hard"]
    else:
        Js = J_smooth(1.0); Jh = J_hard(1.0)
        Js_smooth = Js
        # linearity error ||J(d)-J(d/2)||/||J|| vs central-diff step d
        lin_smooth = []; lin_hard = []
        for d in deltas:
            a_s = J_smooth(d); b_s = J_smooth(d / 2)
            lin_smooth.append(np.linalg.norm(a_s - b_s) / max(np.linalg.norm(a_s), 1e-30))
            a_h = J_hard(d); b_h = J_hard(d / 2)
            lin_hard.append(np.linalg.norm(a_h - b_h) / max(np.linalg.norm(a_h), 1e-30))
        lin_smooth = np.array(lin_smooth); lin_hard = np.array(lin_hard)
        np.savez(cache, Js_smooth=Js_smooth, Jh=Jh, Js=Js, deltas=deltas,
                 lin_smooth=lin_smooth, lin_hard=lin_hard)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    idx = np.arange(len(Js))

    # (a) two Jacobian curves over data index
    axA.plot(idx, Jh, color=TOL["red"], lw=1.1, alpha=0.9,
             label="hard cell masking (staircased)")
    axA.plot(idx, Js, color=TOL["blue"], lw=1.6,
             label="smooth sigmoid boundary")
    axA.set_xlabel("data index")
    axA.set_ylabel(r"$\partial g/\partial\theta$  (per deg)")
    axA.set_title("(a)  dip Jacobian: hard vs smooth boundary\n"
                  "(clean dipping layer)")
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    axA.grid(alpha=0.3); despine(axA)

    # (b) linearity error vs step (log-log); smooth converges, hard does not
    axB.loglog(deltas, lin_hard, "o-", color=TOL["red"], lw=1.8, ms=6,
               label="hard cell masking")
    axB.loglog(deltas, lin_smooth, "s-", color=TOL["blue"], lw=1.8, ms=6,
               label="smooth sigmoid boundary")
    axB.set_xlabel(r"central-difference step  $\Delta$  (deg)")
    axB.set_ylabel(r"linearity error  $\|J(\Delta)-J(\Delta/2)\|/\|J\|$")
    axB.set_title("(b)  finite-difference linearity\n"
                  "(smooth converges; hard floored by staircasing)")
    # legend to the empty lower-right (the red 'hard' curve runs along the TOP-left,
    # so upper-left would overlap it)
    axB.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="0.8")
    axB.grid(alpha=0.3, which="both"); despine(axB)

    fig.tight_layout()
    out = FIGDIR / "Fig7_differentiability.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, lin_smooth, lin_hard, deltas


# ============================================================================
# Fig 8 -- profiled misfit wells zeta(theta)/sigma^2 (curvature = Fisher info)
# ============================================================================
def fig8_misfit():
    survey, mesh = _survey_mesh()
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    GRID = np.arange(-6, 6.01, 0.5)

    cache = HERE / "fig8_misfit.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        curves = z["curves"].item(); Fii = z["Fii"].item()
    else:
        curves = {}; Fii = {}
        for fam in FAMILIES4:
            p0 = FAM[fam]; th0 = p0["dip"]; dips = th0 + GRID
            g_grid = []
            for dd in dips:
                p = dict(p0); p["dip"] = float(dd)
                g, _ = fwd_mp(fam, p, X, Z, wd, survey, mesh); g_grid.append(g)
            g_grid = np.array(g_grid)
            ci = int(np.argmin(np.abs(GRID))); g0 = g_grid[ci]
            zeta = np.array([pquad(g0 - g_grid[k]) for k in range(len(dips))]) / SIGMA ** 2
            curves[fam] = zeta
            # Fisher info F_thetatheta = ||dg/dtheta||^2_PC / sigma^2 (= local curvature/2)
            J = (g_grid[ci+1] - g_grid[ci-1]) / (2 * (dips[1]-dips[0]))
            Fii[fam] = pquad(J) / SIGMA ** 2
        np.savez(cache, curves=np.array(curves, dtype=object),
                 Fii=np.array(Fii, dtype=object))

    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    for fam in FAMILIES4:
        ax.plot(GRID, curves[fam], "o-", color=FAMILY_COLOR[fam], lw=1.8, ms=4,
                label=f"{FAMILY_LABEL[fam]}  " + r"($F_{\theta\theta}$=" +
                      f"{Fii[fam]:.0f})")
    ax.set_xlabel(r"dip offset  $\theta-\theta_0$  (deg)")
    ax.set_ylabel(r"profiled misfit  $\zeta(\theta) = r^\top P_C\, r$")
    ax.set_title("Profiled misfit wells about each family's true dip\n"
                 r"(local curvature $= 2\,F_{\theta\theta}$, the Fisher information)")
    ax.axvline(0.0, color="0.4", ls="--", lw=1.0)
    # (curvature = Fisher info is stated in the title; narrower well = better resolution.
    #  No floating annotation -- it would cross the parabolic arms.)
    ax.legend(loc="upper center", title="Fisher information at " + r"$\theta_0$"
                                        + "  (narrower well = finer dip resolution)",
              title_fontsize=8.5, ncol=2)
    ax.grid(alpha=0.3); despine(ax)
    fig.tight_layout()
    out = FIGDIR / "Fig8_misfit.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, Fii


# ============================================================================
# Fig 9 -- distributions of dip estimates: CASE A (noise only) vs B (model error)
# ============================================================================
def fig9_distributions():
    M = 300; SEED = 12345
    GRID = np.arange(-6, 6.01, 0.5)
    survey, mesh = _survey_mesh()
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    reps = ["clean_dipping_layer", "conductive_fault_zone"]

    cache = HERE / "fig9_distributions.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        store = z["store"].item()
    else:
        rng = np.random.default_rng(SEED)
        store = {}
        for fam in reps:
            p0 = FAM[fam]; th0 = p0["dip"]; dips = th0 + GRID
            g_grid = []
            for dd in dips:
                p = dict(p0); p["dip"] = float(dd)
                g, _ = fwd_mp(fam, p, X, Z, wd, survey, mesh); g_grid.append(g)
            g_grid = np.array(g_grid); N = g_grid.shape[1]
            ci = int(np.argmin(np.abs(GRID))); g0 = g_grid[ci]
            # CASE A: exact model + noise
            epsA = rng.standard_normal((M, N)); thA = np.empty(M)
            for m in range(M):
                thA[m], _ = fit_dip(g0 + SIGMA * epsA[m], g_grid, dips)
            # CASE B: model error (thickness/width +1.5, contrast +0.10)
            pB = dict(p0)
            for k, v in PERT[fam].items():
                pB[k] = pB.get(k, 0.0) + v
            gB, _ = fwd_mp(fam, pB, X, Z, wd, survey, mesh)
            epsB = rng.standard_normal((M, N)); thB = np.empty(M)
            for m in range(M):
                thB[m], _ = fit_dip(gB + SIGMA * epsB[m], g_grid, dips)
            store[fam] = dict(th0=th0, thA=thA, thB=thB)
        np.savez(cache, store=np.array(store, dtype=object))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3))
    for ax, fam in zip(axes, reps):
        s = store[fam]; th0 = s["th0"]; thA = s["thA"]; thB = s["thB"]
        lo = min(thA.min(), thB.min(), th0); hi = max(thA.max(), thB.max(), th0)
        bins = np.linspace(lo - 0.5, hi + 0.5, 40)
        ax.hist(thA, bins=bins, density=True, alpha=0.65, color=FAMILY_COLOR[fam],
                edgecolor="white", linewidth=0.3,
                label="CASE A: noise only (exact model)")
        ax.hist(thB, bins=bins, density=True, alpha=0.5, color=TOL["purple"],
                edgecolor="white", linewidth=0.3,
                label="CASE B: model error (+thickness, +contrast)")
        ax.axvline(th0, color="0.2", ls="-", lw=1.6, label=f"true dip = {th0} deg")
        ax.axvline(thA.mean(), color=FAMILY_COLOR[fam], ls="--", lw=1.4,
                   label=f"mean A = {thA.mean():.2f}")
        ax.axvline(thB.mean(), color=TOL["purple"], ls="--", lw=1.4,
                   label=f"mean B = {thB.mean():.2f}")
        ax.set_xlabel(r"dip estimate  $\hat\theta$  (deg)")
        ax.set_ylabel("density")
        ax.set_title(f"{FAMILY_LABEL[fam]}\n"
                     f"(A std={thA.std():.2f}, B bias={thB.mean()-th0:+.2f})",
                     color=FAMILY_COLOR[fam])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2,
                  fontsize=7.8, columnspacing=1.2, handlelength=1.6)
        ax.grid(alpha=0.3); despine(ax)
    fig.suptitle("Variance vs bias: noise-only scatter is narrow & centred; "
                 "model error shifts and widens the estimate",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGDIR / "Fig9_distributions.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, store


# ============================================================================
# Fig 10 -- dip bias vs magnitude of unmodeled thickness/width perturbation
# ============================================================================
def fig10_bias_sweep():
    M = 60; SEED = 777
    GRID = np.arange(-6, 6.01, 0.5)
    PERTS = np.linspace(-2.0, 2.0, 9)        # m (or m for z0)
    survey, mesh = _survey_mesh()
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))

    cache = HERE / "fig10_bias_sweep.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        bias = z["bias"].item(); crb = z["crb"].item(); slopes = z["slopes"].item()
    else:
        rng = np.random.default_rng(SEED)
        bias = {}; crb = {}; slopes = {}
        for fam in FAMILIES4:
            p0 = FAM[fam]; th0 = p0["dip"]; dips = th0 + GRID
            g_grid = []
            for dd in dips:
                p = dict(p0); p["dip"] = float(dd)
                g, _ = fwd_mp(fam, p, X, Z, wd, survey, mesh); g_grid.append(g)
            g_grid = np.array(g_grid); N = g_grid.shape[1]
            ci = int(np.argmin(np.abs(GRID)))
            J = (g_grid[ci+1] - g_grid[ci-1]) / (2 * (dips[1]-dips[0]))
            crb[fam] = SIGMA / np.sqrt(pquad(J))      # deg
            key = SWEEP_KEY[fam]
            bvals = []
            for dp in PERTS:
                pB = dict(p0); pB[key] = pB.get(key, 0.0) + dp
                gB, _ = fwd_mp(fam, pB, X, Z, wd, survey, mesh)
                eps = rng.standard_normal((M, N)); th = np.empty(M)
                for m in range(M):
                    th[m], _ = fit_dip(gB + SIGMA * eps[m], g_grid, dips)
                bvals.append(th.mean() - th0)
            bias[fam] = np.array(bvals)
            # slope through origin (least squares, deg per m)
            slopes[fam] = float(np.polyfit(PERTS, bias[fam], 1)[0])
        np.savez(cache, bias=np.array(bias, dtype=object),
                 crb=np.array(crb, dtype=object),
                 slopes=np.array(slopes, dtype=object))

    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    for fam in FAMILIES4:
        lbl = SWEEP_KEY[fam]
        ax.plot(PERTS, bias[fam], "o-", color=FAMILY_COLOR[fam], lw=1.8, ms=5,
                label=f"{FAMILY_LABEL[fam]} ({lbl}, {slopes[fam]:+.2f} deg/m)")
    # CRB floor band (use clean family floor, representative; band +/- mean CRB)
    crb_band = float(np.mean(list(crb.values())))
    ax.axhspan(-crb_band, crb_band, color=TOL["grey"], alpha=0.35, zorder=0,
               label=r"CRB floor band  $\pm\sigma_\theta$" + f"  (~{crb_band:.2f} deg)")
    ax.axhline(0, color="0.4", ls="--", lw=1.0)
    ax.axvline(0, color="0.4", ls="--", lw=1.0)
    ax.set_xlabel(r"unmodeled thickness / width / depth perturbation  $\Delta$  (m)")
    ax.set_ylabel(r"dip bias  $\langle\hat\theta\rangle-\theta_{true}$  (deg)")
    ax.set_title("Dip bias from unmodeled geometry perturbation\n"
                 "(near-linear through origin; bias exceeds the CRB floor "
                 "for almost any realistic error)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=8.5)
    ax.grid(alpha=0.3); despine(ax)
    fig.tight_layout()
    out = FIGDIR / "Fig10_bias_sweep.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, slopes, crb_band


# ============================================================================
# Fig 11 -- error budget: CRB floor vs model-error bias; RMSE vs CRB over noise
# ============================================================================
def fig11_budget():
    M = 200; SEED = 2024
    GRID = np.arange(-6, 6.01, 0.5)
    survey, mesh = _survey_mesh()
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))

    cache = HERE / "fig11_budget.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        budget = z["budget"].item(); sweep = z["sweep"].item()
    else:
        rng = np.random.default_rng(SEED)
        budget = {}; sweep = {}
        for fam in FAMILIES4:
            p0 = FAM[fam]; th0 = p0["dip"]; dips = th0 + GRID
            g_grid = []
            for dd in dips:
                p = dict(p0); p["dip"] = float(dd)
                g, _ = fwd_mp(fam, p, X, Z, wd, survey, mesh); g_grid.append(g)
            g_grid = np.array(g_grid); N = g_grid.shape[1]
            ci = int(np.argmin(np.abs(GRID)))
            J = (g_grid[ci+1] - g_grid[ci-1]) / (2 * (dips[1]-dips[0]))
            Jn = np.sqrt(pquad(J))
            # perturbed truth (model error)
            pB = dict(p0)
            for k, v in PERT[fam].items():
                pB[k] = pB.get(k, 0.0) + v
            gB, _ = fwd_mp(fam, pB, X, Z, wd, survey, mesh)
            # @3% budget: CRB floor + model-error bias magnitude
            eps = rng.standard_normal((M, N)); th = np.empty(M)
            for m in range(M):
                th[m], _ = fit_dip(gB + SIGMA * eps[m], g_grid, dips)
            budget[fam] = dict(crb=SIGMA / Jn, bias=abs(th.mean() - th0))
            # noise sweep: CRB floor (linear) vs total RMSE
            crbs = []; rmses = []
            for pct in NOISE_LEVELS:
                crbs.append(pct / Jn)
                eps2 = rng.standard_normal((M, N)); th2 = np.empty(M)
                for m in range(M):
                    th2[m], _ = fit_dip(gB + pct * eps2[m], g_grid, dips)
                b = th2.mean() - th0
                rmses.append(np.sqrt(b**2 + th2.var()))
            sweep[fam] = dict(crb=np.array(crbs), rmse=np.array(rmses))
        np.savez(cache, budget=np.array(budget, dtype=object),
                 sweep=np.array(sweep, dtype=object))

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    # (a) stacked bars: CRB floor + model-error bias @3%
    y = np.arange(len(FAMILIES4))
    crbv = np.array([budget[f]["crb"] for f in FAMILIES4])
    biasv = np.array([budget[f]["bias"] for f in FAMILIES4])
    axA.barh(y, crbv, color=TOL["grey"], label=r"CRB floor (noise, $\sigma$=3%)")
    axA.barh(y, biasv, left=crbv, color=[FAMILY_COLOR[f] for f in FAMILIES4],
             label="model-error bias contribution")
    axA.set_yticks(y); axA.set_yticklabels([FAMILY_LABEL[f] for f in FAMILIES4])
    axA.set_xlabel("dip error budget (deg)")
    axA.set_title("(a)  error budget @3% noise\n(noise floor vs model-error bias)")
    for f, yy, c, b in zip(FAMILIES4, y, crbv, biasv):
        axA.text(c + b + max(crbv + biasv) * 0.01, yy,
                 f"{b/c:.0f}x floor", va="center", fontsize=8)
    axA.set_xlim(right=axA.get_xlim()[1] * 1.18)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    axA.grid(alpha=0.3, axis="x"); despine(axA); axA.invert_yaxis()

    # (b) RMSE vs CRB across noise: CRB grows linearly, bias ~ noise-independent
    x = NOISE_LEVELS * 100
    for fam in FAMILIES4:
        axB.plot(x, sweep[fam]["rmse"], "o-", color=FAMILY_COLOR[fam], lw=1.8, ms=4,
                 label=f"{FAMILY_LABEL[fam]} RMSE")
        axB.plot(x, sweep[fam]["crb"], ":", color=FAMILY_COLOR[fam], lw=1.4)
    axB.plot([], [], "k:", lw=1.4, label="CRB floor (per family)")
    axB.set_xlabel("data noise level (%)")
    axB.set_ylabel("dip error (deg)")
    axB.set_title("(b)  RMSE vs CRB floor across noise\n"
                  "(CRB grows linearly; model-error bias persists -> bias dominates "
                  "at field noise)")
    axB.set_ylim(bottom=0.0)                       # keep origin; gives an empty mid-band
    # legend in the empty band between the dotted CRB floors (low) and flat RMSE lines (high)
    axB.legend(loc="center", ncol=2, fontsize=8, frameon=True, framealpha=0.9,
               edgecolor="0.8", columnspacing=1.2, handlelength=1.8)
    axB.grid(alpha=0.3); despine(axB)

    fig.tight_layout()
    out = FIGDIR / "Fig11_budget.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, budget


def _dims(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def main():
    t0 = time.time()
    print("Generating extended figures (Fig6-Fig11) ...")
    f6 = fig6_kernels();                          print("  Fig6 done")
    f7, lin_s, lin_h, deltas = fig7_differentiability(); print("  Fig7 done")
    f8, Fii = fig8_misfit();                      print("  Fig8 done")
    f9, store9 = fig9_distributions();            print("  Fig9 done")
    f10, slopes, crb_band = fig10_bias_sweep();   print("  Fig10 done")
    f11, budget = fig11_budget();                 print("  Fig11 done")

    print(f"\nAll figures written to {FIGDIR} in {time.time()-t0:.1f}s\n")
    for p in [f6, f7, f8, f9, f10, f11]:
        try:
            w, h = _dims(p); print(f"  {p.name:30s} {w} x {h} px")
        except Exception:
            print(f"  {p.name}")

    print("\n--- key numbers ---")
    print("Fig7 linearity error (smooth vs hard) over steps", list(deltas))
    print("   smooth:", np.array2string(lin_s, precision=2, formatter={'float_kind':lambda x:f'{x:.1e}'}))
    print("   hard  :", np.array2string(lin_h, precision=2, formatter={'float_kind':lambda x:f'{x:.1e}'}))
    print("Fig8 Fisher info F_thetatheta @3%:")
    for f in FAMILIES4: print(f"   {f:24s} {Fii[f]:.1f}")
    print("Fig9 (rep families): A std vs B bias")
    for f, s in store9.items():
        print(f"   {f:24s} A_std={s['thA'].std():.2f}  B_bias={s['thB'].mean()-s['th0']:+.2f}")
    print(f"Fig10 bias slopes (deg per m of perturbation), CRB band ~{crb_band:.2f} deg:")
    for f in FAMILIES4: print(f"   {f:24s} {slopes[f]:+.3f} deg/m  ({SWEEP_KEY[f]})")
    print("Fig11 error budget @3%: CRB floor / model-error bias (x floor):")
    for f in FAMILIES4:
        b = budget[f]; print(f"   {f:24s} crb={b['crb']:.2f} bias={b['bias']:.2f} "
                             f"({b['bias']/b['crb']:.0f}x)")


if __name__ == "__main__":
    main()
