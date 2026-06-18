"""
Monte-Carlo: realized dip-estimation scatter vs the Cramer-Rao FLOOR, plus chi-squared
calibration of the consistency statistic zeta.  (Validation V1 + the honest-floor story.)

For each family:
  - precompute forward responses on a dip grid (theta0 +/- 6 deg, 0.5 deg)  [25 solves]
  - CRB floor: sigma_theta = sigma_noise / ||dg/dtheta||_{P_C0}   (central diff at theta0)
  - CASE A (model exact): data = g(theta0) + sigma*eps ; fit dip on grid -> theta_hat
        realized std(theta_hat) should MATCH the single-parameter CRB  (validates the math)
        zeta_min = profiled chi-square at the fit; should follow chi^2(nu), nu = N - 2
  - CASE B (model error): truth has thickness/contrast OFF the fit grid; fit dip on the clean
        grid -> theta_hat absorbs the mismatch as BIAS+scatter (via the dip<->thickness coupling).
        realized RMSE  >>  CRB floor.  <-- this gap is the honest limit of real interpretation.
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from scipy.stats import norm, chi2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from forward_models import make_survey_mesh, cell_grids
from vcrb_multiparam import build_lnrho, forward_log
from RESIS_Pro import ForwardSolver

HERE = Path(__file__).resolve().parent
SIGMA = 0.03
M = 300
GRID = np.arange(-6, 6.01, 0.5)            # dip offsets (deg)
SEED = 12345

FAM = {
    "clean_dipping_layer":   dict(dip=25, x0=30, z0=2,  thick=5, lc=0.0),
    "dipping_groundwater":   dict(dip=20, x0=35, z0=5,  thick=4, lc=0.0),
    "conductive_fault_zone": dict(dip=45, x0=38, z0=1.5, width=5, lc=0.0),
    "dipping_basement":      dict(dip=30, x0=30, z0=8,  lc=np.log(1500.0/180.0)),
}
# model-error perturbation applied to the TRUTH only (not in the fit grid)
PERT = {
    "clean_dipping_layer":   dict(thick=+1.5, lc=+0.10),
    "dipping_groundwater":   dict(thick=+1.5, lc=+0.10),
    "conductive_fault_zone": dict(width=+1.5, lc=+0.10),
    "dipping_basement":      dict(z0=+1.5, lc=+0.10),
}


def pquad(r):
    """profiled chi-square: r^T P_C r with C=I (homoscedastic unit), scale profiled out."""
    n = len(r)
    return float(r @ r - r.sum() ** 2 / n)


def fit_dip(d, g_grid, dips):
    z = np.array([pquad(d - g_grid[k]) for k in range(len(dips))])
    k = int(np.argmin(z))
    # parabolic refinement
    if 0 < k < len(dips) - 1:
        y0, y1, y2 = z[k - 1], z[k], z[k + 1]
        denom = (y0 - 2 * y1 + y2)
        dk = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        th = dips[k] + dk * (dips[1] - dips[0])
        zmin = y1 - 0.25 * (y0 - y2) * dk
    else:
        th, zmin = dips[k], z[k]
    return th, zmin


def main():
    survey, mesh = make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    rng = np.random.default_rng(SEED)

    rows = []
    zeta_pool = {}
    for fam, p0 in FAM.items():
        th0 = p0["dip"]
        dips = th0 + GRID
        # precompute clean grid responses
        g_grid = []
        for dd in dips:
            p = dict(p0); p["dip"] = float(dd)
            g, _ = forward_log(fam, p, X, Z, wd, survey, mesh)
            g_grid.append(g)
        g_grid = np.array(g_grid)
        N = g_grid.shape[1]
        ci = int(np.argmin(np.abs(GRID)))           # center index (theta0)
        g0 = g_grid[ci]

        # CRB floor (central diff at theta0)
        J = (g_grid[ci + 1] - g_grid[ci - 1]) / (2 * (dips[1] - dips[0]))
        Jn = np.sqrt(pquad(J))
        crb = SIGMA / Jn

        # CASE A: exact model + noise
        epsA = rng.standard_normal((M, N))
        thA = np.empty(M); zA = np.empty(M)
        for m in range(M):
            d = g0 + SIGMA * epsA[m]
            thA[m], zA[m] = fit_dip(d, g_grid, dips)
        realized_A = thA.std()
        zA = zA / SIGMA ** 2                          # r^T C^-1 r with C=sigma^2 I -> chi^2(nu)
        zeta_pool[fam] = zA

        # CASE B: model error (truth perturbed off the fit grid)
        pB = dict(p0)
        for k, v in PERT[fam].items():
            pB[k] = pB.get(k, 0.0) + v
        gB, _ = forward_log(fam, pB, X, Z, wd, survey, mesh)
        epsB = rng.standard_normal((M, N))
        thB = np.empty(M)
        for m in range(M):
            d = gB + SIGMA * epsB[m]
            thB[m], _ = fit_dip(d, g_grid, dips)
        biasB = thB.mean() - th0
        rmseB = np.sqrt(biasB ** 2 + thB.var())

        rows.append(dict(fam=fam, crb=crb, realized_A=realized_A,
                         zmed=np.median(zA), nu=N - 2, biasB=biasB, rmseB=rmseB))
        print(f"{fam:24s} CRB={crb:5.2f}d  realized_A={realized_A:5.2f}d "
              f"(ratio {realized_A/crb:4.2f})  zeta_med={np.median(zA):6.1f} (nu={N-2})  "
              f"| modelerr bias={biasB:+5.2f}d rmse={rmseB:5.2f}d (x{rmseB/crb:4.1f} CRB)")

    print("\n" + "=" * 72)
    print("V1 check: realized_A / CRB should be ~1.0  (CRB math validated)")
    print("zeta_med should be ~ nu  (chi^2 calibration of zeta)")
    print("model-error RMSE >> CRB  => CRB is a floor; real accuracy is model-error-limited")
    print("=" * 72)

    # figure
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    fams = [r["fam"] for r in rows]; y = np.arange(len(fams))
    ax[0].barh(y - 0.2, [r["crb"] for r in rows], 0.4, label="CRB floor", color="#9ec5fe")
    ax[0].barh(y + 0.2, [r["realized_A"] for r in rows], 0.4, label="realized (exact model)", color="#1f6feb")
    ax[0].set_yticks(y); ax[0].set_yticklabels([f.replace("_", "\n") for f in fams], fontsize=7)
    ax[0].set_xlabel("dip std-error (deg)"); ax[0].legend()
    ax[0].set_title("V1: realized matches CRB when model exact")

    nu = rows[0]["nu"]
    allz = np.concatenate(list(zeta_pool.values()))
    ax[1].hist(allz, bins=40, density=True, alpha=0.6, color="#1f6feb", label="zeta_min (MC)")
    xx = np.linspace(allz.min(), allz.max(), 200)
    ax[1].plot(xx, chi2.pdf(xx, nu), "r-", lw=2, label=f"chi^2(nu={nu})")
    ax[1].set_xlabel("zeta"); ax[1].set_title("zeta calibration vs chi-square"); ax[1].legend()

    ax[2].barh(y - 0.2, [r["crb"] for r in rows], 0.4, label="CRB floor", color="#9ec5fe")
    ax[2].barh(y + 0.2, [r["rmseB"] for r in rows], 0.4, label="realized RMSE (model error)", color="#d1495b")
    ax[2].set_yticks(y); ax[2].set_yticklabels([f.replace("_", "\n") for f in fams], fontsize=7)
    ax[2].set_xlabel("dip error (deg)"); ax[2].set_xscale("log"); ax[2].legend()
    ax[2].set_title("the honest gap: model error >> CRB floor")
    fig.tight_layout()
    out = HERE / "monte_carlo_realized.png"; fig.savefig(out, dpi=130)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
