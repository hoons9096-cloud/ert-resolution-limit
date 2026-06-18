"""
make_figures.py -- regenerate ALL publication-grade figures for the ERT
discriminability / dip-resolution theory paper in one consistent style.

Reuses the validated forward-modeling and CRB logic from the four probes:
  v3_equivalence_probe, vcrb_dip_resolution, vcrb_multiparam, monte_carlo_realized
(imported / copied builders -- NO new physics).

Run:
  cd /Users/choejeonghun/RP/Geophysics_Theory
  PYTHONPATH=/Users/choejeonghun/RP python3 make_figures.py

Outputs 300-dpi PNGs into ./figures/.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, time
from pathlib import Path
import numpy as np
from scipy.stats import norm, chi2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # for geo_* + probe modules
FIGDIR = HERE / "figures"; FIGDIR.mkdir(exist_ok=True)

from forward_models import make_survey_mesh, cell_grids
from forward_models import template_models
from RESIS_Pro import ForwardSolver

# reuse builders directly from the probes (no reinvented physics)
from vcrb_dip_resolution import build_model, forward_log as fwd_dip, profiled_quadratic
from vcrb_multiparam import build_lnrho, forward_log as fwd_mp

# ----------------------------------------------------------------------------
# GLOBAL STYLE (publication-grade, colorblind-safe, ASCII-safe labels)
# ----------------------------------------------------------------------------
# Paul Tol "bright" qualitative palette (colorblind-safe).
TOL = {
    "blue":   "#4477AA",
    "cyan":   "#66CCEE",
    "green":  "#228833",
    "yellow": "#CCBB44",
    "red":    "#EE6677",
    "purple": "#AA3377",
    "grey":   "#BBBBBB",
}
# Consistent color PER STRUCTURAL FAMILY across every figure.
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
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

NOISE_FLOOR = 0.001
PE_TARGET = 0.05
TAU = 2.0 * norm.ppf(1 - PE_TARGET)
NOISE_LEVELS = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.10])
REF_NOISE = 0.03
DELTA = 1.0

FAMILIES = ["clean_dipping_layer", "covered_dipping_layer", "dipping_groundwater",
            "conductive_fault_zone", "dipping_basement"]
BASE_DIP = {"clean_dipping_layer": 25, "covered_dipping_layer": 25,
            "dipping_groundwater": 20, "conductive_fault_zone": 45,
            "dipping_basement": 30}


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _survey_mesh():
    return make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)


# ============================================================================
# Fig 1 -- dip sensitivity kernel dg/dtheta as a pseudosection
# ============================================================================
def fig1_sensitivity():
    survey, mesh = _survey_mesh()
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    fam = "clean_dipping_layer"; th = BASE_DIP[fam]
    g_p, _ = fwd_dip(build_model(fam, th + DELTA, mesh, wd), survey, mesh)
    g_m, _ = fwd_dip(build_model(fam, th - DELTA, mesh, wd), survey, mesh)
    J = (g_p - g_m) / (2 * DELTA)                       # d ln(rho_a)/dtheta per deg

    xm = np.array([m["x"] for m in survey.measurements])
    nl = np.array([m["n"] for m in survey.measurements])

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    vmax = np.percentile(np.abs(J), 99)
    sc = ax.scatter(xm, nl, c=J, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    s=120, marker="s", edgecolors="0.25", linewidths=0.4)
    ax.set_xlabel("electrode position  x (m)")
    ax.set_ylabel(r"dipole separation level  $n$")
    ax.set_yticks(sorted(set(nl)))
    ax.invert_yaxis()
    ax.set_title(r"Dip sensitivity kernel  $\partial g/\partial\theta$  "
                 "(clean dipping layer, " + f"{th}" + r"$\,$deg)")
    ax.grid(alpha=0.25)
    despine(ax)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(r"$\partial \ln\rho_a / \partial\theta$  (per deg)")
    fig.tight_layout()
    out = FIGDIR / "Fig1_sensitivity.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


# ============================================================================
# Fig 2 -- CRB sigma_theta vs noise (linear scaling), per family
# ============================================================================
def fig2_crb_vs_noise():
    survey, mesh = _survey_mesh()
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    slopes = {}; sig = {}
    for fam in FAMILIES:
        th = BASE_DIP[fam]
        g_p, ra_p = fwd_dip(build_model(fam, th + DELTA, mesh, wd), survey, mesh)
        g_m, ra_m = fwd_dip(build_model(fam, th - DELTA, mesh, wd), survey, mesh)
        g_0, ra_0 = fwd_dip(build_model(fam, th, mesh, wd), survey, mesh)
        J = (g_p - g_m) / (2 * DELTA)
        sigma_shape = np.sqrt(1.0 + (NOISE_FLOOR / ra_0) ** 2)
        cinv0 = 1.0 / sigma_shape ** 2
        Jnorm0 = np.sqrt(profiled_quadratic(J, cinv0))
        sig[fam] = NOISE_LEVELS / Jnorm0                # deg, linear in noise
        slopes[fam] = 1.0 / Jnorm0 / 100.0              # deg per % (noise as fraction/100)

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    x = NOISE_LEVELS * 100
    for fam in FAMILIES:
        ax.plot(x, sig[fam], "o-", color=FAMILY_COLOR[fam], lw=1.8, ms=5,
                label=f"{FAMILY_LABEL[fam]}  ({slopes[fam]:.3f} deg/%)")
    ax.set_xlabel("data noise level (%)")
    ax.set_ylabel(r"CRB dip std-error  $\sigma_\theta$  (deg)")
    ax.set_title("ERT dip resolution limit (Cramer-Rao):\n"
                 "linear in noise, family-dependent slope")
    ax.legend(title="slope = " + r"$\sigma_\theta/$noise", title_fontsize=8.5,
              loc="upper left")
    ax.grid(alpha=0.3)
    despine(ax)
    fig.tight_layout()
    out = FIGDIR / "Fig2_crb_vs_noise.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, sig


# ============================================================================
# Fig 3 -- (a) single vs marginal CRB + inflation; (b) dip-nuisance corr
# ============================================================================
def fig3_tradeoff():
    survey, mesh = _survey_mesh()
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    FAM = {
        "clean_dipping_layer":   dict(dip=25, x0=30, z0=2,  thick=5, lc=0.0),
        "dipping_groundwater":   dict(dip=20, x0=35, z0=5,  thick=4, lc=0.0),
        "conductive_fault_zone": dict(dip=45, x0=38, z0=1.5, width=5, lc=0.0),
        "dipping_basement":      dict(dip=30, x0=30, z0=8,  lc=np.log(1500.0/180.0)),
    }
    STEP = {"dip": 1.0, "x0": 1.0, "z0": 0.5, "thick": 0.5, "width": 0.5, "lc": 0.05}
    PRETTY = {"dip": "dip", "x0": "x0", "z0": "z0", "thick": "thickness",
              "width": "width", "lc": "log-contrast"}

    rows = []
    corr_store = {}
    for fam, p0 in FAM.items():
        keys = list(p0.keys())
        Jcols = []
        for k in keys:
            pp = dict(p0); pm = dict(p0)
            pp[k] = p0[k] + STEP[k]; pm[k] = p0[k] - STEP[k]
            gp, _ = fwd_mp(fam, pp, X, Z, wd, survey, mesh)
            gm, _ = fwd_mp(fam, pm, X, Z, wd, survey, mesh)
            Jcols.append((gp - gm) / (2 * STEP[k]))
        Jmat = np.array(Jcols).T
        cinv = np.ones(Jmat.shape[0]); s = cinv.sum()
        PJ = Jmat * cinv[:, None] - np.outer(cinv, (cinv @ Jmat) / s)
        F = Jmat.T @ PJ
        di = keys.index("dip")
        Finv = np.linalg.inv(F + 1e-12 * np.eye(len(keys)))
        sig_marg = np.sqrt(Finv[di, di]) * REF_NOISE
        sig_single = (1.0 / np.sqrt(F[di, di])) * REF_NOISE
        infl = sig_marg / sig_single
        D = np.sqrt(np.diag(Finv))
        corr = Finv[di] / (D[di] * D); corr[di] = 0.0
        worst = keys[int(np.argmax(np.abs(corr)))]
        rows.append(dict(fam=fam, single=sig_single, marg=sig_marg, infl=infl,
                         worst=worst, worst_r=corr[int(np.argmax(np.abs(corr)))]))
        corr_store[fam] = {PRETTY[keys[j]]: corr[j] for j in range(len(keys)) if keys[j] != "dip"}

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # (a) single vs marginal bar chart with inflation labels
    fams = [r["fam"] for r in rows]; y = np.arange(len(fams))
    axA.barh(y - 0.2, [r["single"] for r in rows], 0.4,
             color=TOL["grey"], label="single-parameter CRB (geometry known)")
    axA.barh(y + 0.2, [r["marg"] for r in rows], 0.4,
             color=[FAMILY_COLOR[f] for f in fams], label="marginal CRB (trade-offs)")
    axA.set_yticks(y); axA.set_yticklabels([FAMILY_LABEL[f] for f in fams])
    axA.set_xscale("log")
    axA.set_xlabel(r"CRB dip std-error  $\sigma_\theta$  @ 3% noise (deg)")
    axA.set_title("(a)  single-parameter vs marginal CRB")
    for r, yy in zip(rows, y):
        axA.text(r["marg"] * 1.05, yy + 0.2, f"{r['marg']:.2f} deg  "
                 + r"($\times$" + f"{r['infl']:.1f})", va="center", fontsize=8)
    axA.set_xlim(right=axA.get_xlim()[1] * 1.8)          # headroom for value labels
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    axA.grid(alpha=0.3, axis="x"); despine(axA)
    axA.invert_yaxis()

    # (b) dip<->nuisance Fisher correlation, grouped bars per family
    nuis = ["x0", "z0", "thickness", "width", "log-contrast"]
    yb = np.arange(len(nuis))
    n_f = len(fams); h = 0.8 / n_f
    for i, fam in enumerate(fams):
        vals = [abs(corr_store[fam].get(nm, np.nan)) for nm in nuis]
        off = (i - (n_f - 1) / 2) * h
        axB.barh(yb + off, vals, h, color=FAMILY_COLOR[fam],
                 label=FAMILY_LABEL[fam], edgecolor="white", linewidth=0.4)
    axB.set_yticks(yb); axB.set_yticklabels(nuis)
    axB.set_xlabel(r"$|r|$ : dip$\leftrightarrow$nuisance Fisher correlation")
    axB.set_title("(b)  dip-nuisance trade-off coupling")
    axB.axvline(0.90, color="0.3", ls="--", lw=1.0)
    axB.text(0.90, len(nuis) - 0.4, r" $r=0.90$", fontsize=8, color="0.3")
    axB.set_xlim(0, 1.05)
    axB.legend(fontsize=7.5, loc="upper right")
    axB.grid(alpha=0.3, axis="x"); despine(axB)
    axB.invert_yaxis()

    fig.tight_layout()
    out = FIGDIR / "Fig3_tradeoff.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, rows


# ============================================================================
# Fig 4 -- Monte Carlo: (a) realized vs CRB, (b) zeta vs chi^2, (c) model-error gap
# ============================================================================
def fig4_montecarlo():
    SIGMA = 0.03; M = 5000; SEED = 12345   # M raised so realised/CRB is robust (MC band ~1%)
    GRID = np.arange(-6, 6.01, 0.5)
    survey, mesh = _survey_mesh()
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    rng = np.random.default_rng(SEED)

    FAM = {
        "clean_dipping_layer":   dict(dip=25, x0=30, z0=2,  thick=5, lc=0.0),
        "dipping_groundwater":   dict(dip=20, x0=35, z0=5,  thick=4, lc=0.0),
        "conductive_fault_zone": dict(dip=45, x0=38, z0=1.5, width=5, lc=0.0),
        "dipping_basement":      dict(dip=30, x0=30, z0=8,  lc=np.log(1500.0/180.0)),
    }
    PERT = {
        "clean_dipping_layer":   dict(thick=+1.5, lc=+0.10),
        "dipping_groundwater":   dict(thick=+1.5, lc=+0.10),
        "conductive_fault_zone": dict(width=+1.5, lc=+0.10),
        "dipping_basement":      dict(z0=+1.5, lc=+0.10),
    }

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

    cache = HERE / "mc_results_fig4.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        rows = list(d["rows"]); zeta_pool = d["zeta_pool"].item(); nu = int(d["nu"])
    else:
        rows = []; zeta_pool = {}
        for fam, p0 in FAM.items():
            th0 = p0["dip"]; dips = th0 + GRID
            g_grid = []
            for dd in dips:
                p = dict(p0); p["dip"] = float(dd)
                g, _ = fwd_mp(fam, p, X, Z, wd, survey, mesh); g_grid.append(g)
            g_grid = np.array(g_grid); N = g_grid.shape[1]
            ci = int(np.argmin(np.abs(GRID))); g0 = g_grid[ci]
            J = (g_grid[ci+1] - g_grid[ci-1]) / (2 * (dips[1]-dips[0]))
            crb = SIGMA / np.sqrt(pquad(J))
            epsA = rng.standard_normal((M, N)); thA = np.empty(M); zA = np.empty(M)
            for m in range(M):
                d = g0 + SIGMA * epsA[m]; thA[m], zA[m] = fit_dip(d, g_grid, dips)
            realized_A = thA.std(); zA = zA / SIGMA ** 2; zeta_pool[fam] = zA
            pB = dict(p0)
            for k, v in PERT[fam].items():
                pB[k] = pB.get(k, 0.0) + v
            gB, _ = fwd_mp(fam, pB, X, Z, wd, survey, mesh)
            epsB = rng.standard_normal((M, N)); thB = np.empty(M)
            for m in range(M):
                d = gB + SIGMA * epsB[m]; thB[m], _ = fit_dip(d, g_grid, dips)
            biasB = thB.mean() - th0; rmseB = np.sqrt(biasB**2 + thB.var())
            rows.append(dict(fam=fam, crb=crb, realized_A=realized_A,
                             zmed=float(np.median(zA)), rmseB=rmseB, biasB=biasB))
            nu = N - 2
        np.savez(cache, rows=np.array(rows, dtype=object),
                 zeta_pool=np.array(zeta_pool, dtype=object), nu=nu)

    fams = [r["fam"] for r in rows]; y = np.arange(len(fams))

    def _bump(axes):  # enlarge every text element so figures stay legible when downscaled
        for a in np.atleast_1d(axes).ravel():
            a.title.set_fontsize(15)
            a.xaxis.label.set_fontsize(14); a.yaxis.label.set_fontsize(14)
            a.tick_params(labelsize=12)
            for t in a.texts:
                t.set_fontsize(12)
            lg = a.get_legend()
            if lg is not None:
                for t in lg.get_texts():
                    t.set_fontsize(12)

    # ===== Figure A: validation (realized vs CRB) + model-error gap (two bar panels) =====
    figb, ax = plt.subplots(1, 2, figsize=(12.5, 5.6))
    # (a) realized vs CRB floor
    ax[0].barh(y - 0.2, [r["crb"] for r in rows], 0.4, color=TOL["grey"], label="CRB floor")
    ax[0].barh(y + 0.2, [r["realized_A"] for r in rows], 0.4,
               color=[FAMILY_COLOR[f] for f in fams], label="realized (exact model)")
    ax[0].set_yticks(y); ax[0].set_yticklabels([FAMILY_LABEL[f] for f in fams])
    ax[0].set_xlabel(r"dip std-error  $\sigma_\theta$  (deg)")
    ax[0].set_title("(a)  realized scatter matches CRB\n(exact model, ratio ~ 1.0)")
    for r, yy in zip(rows, y):
        ax[0].text(max(r["crb"], r["realized_A"]) * 1.03, yy,
                   f"x{r['realized_A']/r['crb']:.2f}", va="center", fontsize=10)
    ax[0].set_xlim(right=ax[0].get_xlim()[1] * 1.18)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    despine(ax[0]); ax[0].invert_yaxis(); ax[0].grid(alpha=0.3, axis="x")
    # (b) model-error RMSE vs CRB floor (log x)
    ax[1].barh(y - 0.2, [r["crb"] for r in rows], 0.4, color=TOL["grey"], label="CRB floor")
    ax[1].barh(y + 0.2, [r["rmseB"] for r in rows], 0.4, color=TOL["purple"],
               label="realized RMSE (model error)")
    ax[1].set_yticks(y); ax[1].set_yticklabels([FAMILY_LABEL[f] for f in fams])
    ax[1].set_xscale("log"); ax[1].set_xlabel("dip error (deg)")
    ax[1].set_title("(b)  the honest gap:\nmodel error >> CRB floor")
    for r, yy in zip(rows, y):
        ax[1].text(r["rmseB"] * 1.05, yy + 0.2,
                   f"x{r['rmseB']/r['crb']:.0f}", va="center", fontsize=10)
    ax[1].set_xlim(right=ax[1].get_xlim()[1] * 1.5)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    despine(ax[1]); ax[1].invert_yaxis(); ax[1].grid(alpha=0.3, axis="x")
    _bump(ax); figb.tight_layout()
    out = FIGDIR / "Fig4_montecarlo.png"; figb.savefig(out, bbox_inches="tight"); plt.close(figb)

    # ===== Figure B: zeta calibration, standalone & large (the credibility centre) =====
    figz, az = plt.subplots(figsize=(8.6, 5.8))
    allz = np.concatenate([np.asarray(zeta_pool[f]) for f in fams])
    az.hist(allz, bins=50, density=True, alpha=0.72, color=TOL["blue"],
            edgecolor="white", linewidth=0.3, label=r"$\zeta$ (Monte Carlo, $M=5000$)")
    xx = np.linspace(allz.min(), allz.max(), 300)
    az.plot(xx, chi2.pdf(xx, nu), color=TOL["red"], lw=2.4,
            label=r"$\chi^2(\nu=" + f"{nu}" + r")$ pdf")
    az.axvline(chi2.median(nu), color="0.3", ls="--", lw=1.2,
               label=r"$\chi^2$ median $= " + f"{chi2.median(nu):.0f}" + r"$")
    az.set_xlabel(r"$\zeta = r^\top P_C\, r$"); az.set_ylabel("density")
    az.set_title(r"$\zeta$ calibration against $\chi^2(\nu)$, $\nu = N-2 = " + f"{nu}" + r"$")
    az.legend(loc="upper right"); despine(az); az.grid(alpha=0.3)
    _bump(az); az.title.set_fontsize(14); figz.tight_layout()
    outz = FIGDIR / "Fig4b_zeta.png"; figz.savefig(outz, bbox_inches="tight"); plt.close(figz)
    return out, rows, nu


# ============================================================================
# Fig 5 -- (a) Delta_ij discriminability matrix; (b) classes vs noise
# ============================================================================
def _raw_log_library():
    survey, mesh = _survey_mesh()
    cache = HERE / "raw_log_library_paper_ne30_n6.npz"
    tpl = template_models(mesh, level="paper")
    fam = np.array([t["family"] for t in tpl])
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["G"], fam, d["ref"]
    G = []
    for t in tpl:
        solver = ForwardSolver(mesh, t["rho"])
        ra = solver.compute_data(survey, callback=lambda j, n: None)
        G.append(np.log(np.maximum(ra, 1e-6)))
    G = np.asarray(G, float); ref = np.exp(np.median(G, axis=0))
    np.savez_compressed(cache, G=G, ref=ref)
    return G, fam, ref


def _delta_matrix(G, sigma):
    cinv = 1.0 / sigma ** 2; s = cinv.sum(); K = G.shape[0]
    D = np.zeros((K, K))
    for i in range(K):
        diff = G[i] - G
        quad = np.einsum("kn,kn->k", diff, diff * cinv)
        corr = (diff @ cinv) ** 2 / s
        D[i] = np.sqrt(np.maximum(quad - corr, 0.0))
    return D


def fig5_equivalence():
    G, fam, ref = _raw_log_library()
    K = G.shape[0]
    fams = sorted(set(fam))

    # reference-noise Delta matrix, family-block ordered
    sigma_ref = np.sqrt(REF_NOISE ** 2 + (NOISE_FLOOR / ref) ** 2)
    D = _delta_matrix(G, sigma_ref)
    order = np.argsort(fam, kind="stable")
    Dord = D[np.ix_(order, order)]
    fam_ord = fam[order]
    bounds = [0] + [i for i in range(1, K) if fam_ord[i] != fam_ord[i-1]] + [K]
    centers = [(bounds[i] + bounds[i+1]) / 2 - 0.5 for i in range(len(bounds)-1)]
    blk_labels = [fam_ord[bounds[i]] for i in range(len(bounds)-1)]

    # noise sweep: number of classes
    NL = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
    ncl = []
    for pct in NL:
        sigma = np.sqrt(pct ** 2 + (NOISE_FLOOR / ref) ** 2)
        Dp = _delta_matrix(G, sigma)
        adj = (Dp < TAU) & ~np.eye(K, dtype=bool)
        ncomp, _ = connected_components(csr_matrix(adj), directed=False)
        ncl.append(ncomp)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15.5, 6.6),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) Delta matrix, log color
    Dplot = np.where(Dord > 0, Dord, np.nan)
    im = axA.imshow(Dplot, cmap="viridis", origin="upper",
                    norm=matplotlib.colors.LogNorm(vmin=max(np.nanmin(Dplot), 1e-2),
                                                   vmax=np.nanpercentile(Dplot, 99)))
    for b in bounds[1:-1]:
        axA.axhline(b - 0.5, color="w", lw=0.7)
        axA.axvline(b - 0.5, color="w", lw=0.7)
    # only label multi-template families; single-template blocks are 1 px wide and
    # their centred labels collide -- leave them unlabelled (noted in the caption).
    sizes = [bounds[i+1] - bounds[i] for i in range(len(blk_labels))]
    labels = [FAMILY_LABEL.get(b, b) if sz >= 3 else "" for b, sz in zip(blk_labels, sizes)]
    axA.set_xticks(centers)
    axA.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    axA.set_yticks(centers)
    axA.set_yticklabels(labels, fontsize=9)
    axA.set_title(r"(a)  discriminability matrix  $\Delta_{ij}$" +
                  f"  (noise = {REF_NOISE*100:.0f}%, K = {K})")
    cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.02)
    cb.set_label(r"$\Delta_{ij}$  (log scale)")

    # (b) classes vs noise
    x = np.array(NL) * 100
    axB.axhline(K, color=TOL["grey"], ls=":", lw=1.0,
                label=f"K = {K} (all separable)")
    axB.axhline(len(fams), color=TOL["yellow"], ls=":", lw=1.0,
                label=f"{len(fams)} families")
    axB.axhline(1, color=TOL["red"], ls=":", lw=1.0, label="1 (all collapsed)")
    axB.plot(x, ncl, "o-", color=TOL["green"], lw=2.0, ms=6, zorder=5,
             label="ERT equivalence classes")
    axB.set_xlabel("data noise level (%)")
    axB.set_ylabel("number of ERT equivalence classes")
    axB.set_title(r"(b)  classes merge as noise rises ($\tau$ = " + f"{TAU:.2f})")
    axB.set_ylim(0, K * 1.16)               # headroom above the data so labels/K-line clear
    axB.legend(loc="center", frameon=True, framealpha=0.9, edgecolor="0.8")
    despine(axB); axB.grid(alpha=0.3)
    for xi, ni in zip(x, ncl):
        axB.annotate(f"{ni}", (xi, ni), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=8)

    fig.tight_layout()
    out = FIGDIR / "Fig5_equivalence.png"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out, ncl, K


def _dims(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def main():
    t0 = time.time()
    print("Generating publication figures ...")
    f1 = fig1_sensitivity();            print("  Fig1 done")
    f2, sig = fig2_crb_vs_noise();      print("  Fig2 done")
    f3, rows3 = fig3_tradeoff();        print("  Fig3 done")
    f4, rows4, nu = fig4_montecarlo();  print("  Fig4 done")
    f5, ncl, K = fig5_equivalence();    print("  Fig5 done")

    print(f"\nAll figures written to {FIGDIR} in {time.time()-t0:.1f}s\n")
    for p in [f1, f2, f3, f4, f5]:
        try:
            w, h = _dims(p); print(f"  {p.name:28s} {w} x {h} px")
        except Exception:
            print(f"  {p.name}")

    print("\n--- key numbers (compare to THEORY_SKELETON.md) ---")
    print("Fig2 sigma_theta @3% (deg):")
    for fam in FAMILIES:
        print(f"   {fam:24s} {sig[fam][2]:.3f}")
    print("Fig3 marginal CRB / inflation:")
    for r in rows3:
        print(f"   {r['fam']:24s} single={r['single']:.2f} marg={r['marg']:.2f} "
              f"infl={r['infl']:.1f}x worst={r['worst']} r={r['worst_r']:+.2f}")
    print(f"Fig4 (nu={nu}):")
    for r in rows4:
        print(f"   {r['fam']:24s} CRB={r['crb']:.2f} realized={r['realized_A']:.2f} "
              f"ratio={r['realized_A']/r['crb']:.2f} zeta_med={r['zmed']:.1f} "
              f"bias={r['biasB']:+.2f} rmse={r['rmseB']:.2f} x{r['rmseB']/r['crb']:.1f}")
    print(f"Fig5 classes vs noise: {ncl}  (K={K})")


if __name__ == "__main__":
    main()
