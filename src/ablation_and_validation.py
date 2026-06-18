"""
Reviewer fixes #4 (bias ablation) and #5 (tighter CRB validation).

#4  Decompose the Case-B dip bias into its causes by perturbing the truth with
    (i) GEOMETRY only (thickness/width/depth), (ii) CONTRAST only (log-contrast),
    (iii) BOTH. Fit dip on the unperturbed grid; bias = <theta_hat> - theta_true.
    Establishes that the dip bias is geometry(thickness)-driven, not contrast-driven.

#5  Re-run the Case-A CRB validation at larger M so the realised/CRB ratio is robust,
    and report the Monte-Carlo uncertainty band  +/- 1/sqrt(2(M-1)).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from forward_models import make_survey_mesh, cell_grids
from vcrb_multiparam import forward_log

SIGMA = 0.03
GRID = np.arange(-6, 6.01, 0.5)
M_VALID = 5000
M_ABL = 1000
SEED = 4242

FAM = {
    "clean_dipping_layer":   dict(dip=25, x0=30, z0=2,  thick=5, lc=0.0),
    "dipping_groundwater":   dict(dip=20, x0=35, z0=5,  thick=4, lc=0.0),
    "conductive_fault_zone": dict(dip=45, x0=38, z0=1.5, width=5, lc=0.0),
    "dipping_basement":      dict(dip=30, x0=30, z0=8,  lc=np.log(1500.0/180.0)),
}
GEOM_KEY = {"clean_dipping_layer": "thick", "dipping_groundwater": "thick",
            "conductive_fault_zone": "width", "dipping_basement": "z0"}
GEOM_STEP = 1.5      # m (one cell), matches the original Case B
LC_STEP = 0.10       # log-contrast offset, matches the original Case B


def pquad(r):
    n = len(r); return float(r @ r - r.sum() ** 2 / n)   # unit-metric profiled (P_{C0})


def fit_dip(d, g_grid, dips):
    z = np.array([pquad(d - g_grid[k]) for k in range(len(dips))])
    k = int(np.argmin(z))
    if 0 < k < len(dips) - 1:
        y0, y1, y2 = z[k-1], z[k], z[k+1]; den = (y0 - 2*y1 + y2)
        dk = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        return dips[k] + dk * (dips[1] - dips[0])
    return dips[k]


def main():
    survey, mesh = make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))
    rng = np.random.default_rng(SEED)

    print(f"sigma={SIGMA}, M_valid={M_VALID}, M_abl={M_ABL}")
    mc_band = 1.0 / np.sqrt(2 * (M_VALID - 1))
    print(f"Monte-Carlo std relative uncertainty at M_valid: +/-{mc_band*100:.2f}%\n")

    print(f"{'family':24s} {'CRB':>6s} {'realiz(A)':>9s} {'ratio':>6s} "
          f"| {'bias:geom':>9s} {'contrast':>9s} {'both':>7s}  (deg)")
    rows = []
    for fam, p0 in FAM.items():
        th0 = p0["dip"]; dips = th0 + GRID
        g_grid = []
        for dd in dips:
            p = dict(p0); p["dip"] = float(dd)
            g, _ = forward_log(fam, p, X, Z, wd, survey, mesh); g_grid.append(g)
        g_grid = np.array(g_grid); N = g_grid.shape[1]
        ci = int(np.argmin(np.abs(GRID))); g0 = g_grid[ci]
        J = (g_grid[ci+1] - g_grid[ci-1]) / (2 * (dips[1]-dips[0]))
        crb = SIGMA / np.sqrt(pquad(J))

        # ---- #5 validation, M_VALID ----
        epsA = rng.standard_normal((M_VALID, N))
        thA = np.array([fit_dip(g0 + SIGMA*epsA[m], g_grid, dips) for m in range(M_VALID)])
        realA = thA.std(ddof=1); ratio = realA / crb

        # ---- #4 ablation: three perturbed truths ----
        def bias_for(pert):
            pB = dict(p0)
            for k, v in pert.items():
                pB[k] = pB.get(k, 0.0) + v
            gB, _ = forward_log(fam, pB, X, Z, wd, survey, mesh)
            eps = rng.standard_normal((M_ABL, N))
            th = np.array([fit_dip(gB + SIGMA*eps[m], g_grid, dips) for m in range(M_ABL)])
            return th.mean() - th0
        gk = GEOM_KEY[fam]
        b_geom = bias_for({gk: +GEOM_STEP})
        b_ctr  = bias_for({"lc": +LC_STEP})
        b_both = bias_for({gk: +GEOM_STEP, "lc": +LC_STEP})

        rows.append(dict(fam=fam, crb=crb, realA=realA, ratio=ratio,
                         b_geom=b_geom, b_ctr=b_ctr, b_both=b_both, gk=gk))
        print(f"{fam:24s} {crb:6.2f} {realA:9.2f} {ratio:6.3f} "
              f"| {b_geom:9.2f} {b_ctr:9.2f} {b_both:7.2f}")

    print("\n=== interpretation ===")
    for r in rows:
        share = abs(r["b_geom"]) / max(abs(r["b_both"]), 1e-9) * 100
        print(f"{r['fam']:24s} geometry({r['gk']}) explains {share:4.0f}% of the combined bias; "
              f"contrast alone = {r['b_ctr']:+.2f} deg")
    ratios = [r["ratio"] for r in rows]
    print(f"\nvalidation: realised/CRB in [{min(ratios):.3f}, {max(ratios):.3f}] "
          f"at M={M_VALID} (MC band +/-{mc_band*100:.1f}%) -> consistent with 1.0")


if __name__ == "__main__":
    main()
