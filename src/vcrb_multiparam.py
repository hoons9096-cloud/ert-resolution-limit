"""
MULTI-PARAMETER CRB on dip (the rigorous object).

Single-parameter CRB assumes all other geometry is known -> over-optimistic, ignores the
dip<->depth/thickness/contrast trade-offs that ARE ERT non-uniqueness. Here we build the full
Fisher matrix over (dip, x0, z0, thickness/width, log-contrast), invert it, and take the dip
diagonal. The MARGINAL dip CRB accounts for the trade-offs.

    F_ij(unit-noise) = (dg/dp_i)^T P_C (dg/dp_j)
    sigma_theta_marginal = sqrt( (F^-1)_{dip,dip} ) * sigma_noise        [honest]
    sigma_theta_single   = 1 / sqrt( F_{dip,dip} ) * sigma_noise         [optimistic]
    inflation = marginal / single   (how much the trade-offs cost)
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from forward_models import make_survey_mesh, cell_grids
from RESIS_Pro import ForwardSolver

HERE = Path(__file__).resolve().parent
NOISE_FLOOR = 0.001
REF_NOISE = 0.03


def _sig(u): return 1.0 / (1.0 + np.exp(-np.clip(u, -60, 60)))


def build_lnrho(family, p, X, Z, wd):
    """ln rho from a parameter dict p; smooth in all params."""
    d = p["dip"]; t = np.tan(np.radians(d))
    if family == "clean_dipping_layer":
        lr = np.full_like(X, np.log(500.0))
        top = t * (X - p["x0"]) + p["z0"]
        w = _sig((Z - top) / wd) * _sig((top + p["thick"] - Z) / wd)
        lr = lr * (1 - w) + (np.log(45.0) + p["lc"]) * w
    elif family == "dipping_groundwater":
        lr = np.full_like(X, np.log(450.0))
        top = t * (X - p["x0"]) + p["z0"]
        w = _sig((Z - top) / wd) * _sig((top + p["thick"] - Z) / wd)
        lr = lr * (1 - w) + (np.log(18.0) + p["lc"]) * w
        lr = lr * (1 - _sig((4 - Z) / wd)) + np.log(130.0) * _sig((4 - Z) / wd)
    elif family == "conductive_fault_zone":
        lr = np.full_like(X, np.log(600.0))
        dist = np.abs(Z - (t * (X - p["x0"]) + p["z0"])) / np.sqrt(1 + t ** 2)
        w = _sig((p["width"] / 2 - dist) / wd)
        lr = lr * (1 - w) + (np.log(25.0) + p["lc"]) * w
    elif family == "dipping_basement":
        b = t * (X - p["x0"]) + p["z0"]
        w = _sig((Z - b) / wd)
        lr = np.log(180.0) * (1 - w) + (np.log(180.0) + p["lc"]) * w
        lr = lr * (1 - _sig((3 - Z) / wd)) + np.log(100.0) * _sig((3 - Z) / wd)
    else:
        raise ValueError(family)
    return lr.ravel()


def forward_log(family, p, X, Z, wd, survey, mesh):
    rho = np.exp(build_lnrho(family, p, X, Z, wd))
    solver = ForwardSolver(mesh, rho)
    ra = solver.compute_data(survey, callback=lambda a, b: None)
    return np.log(np.maximum(ra, 1e-6)), ra


def main():
    survey, mesh = make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)
    X, Z = cell_grids(mesh)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))

    FAM = {
        "clean_dipping_layer":   dict(dip=25, x0=30, z0=2,  thick=5, lc=0.0),
        "dipping_groundwater":   dict(dip=20, x0=35, z0=5,  thick=4, lc=0.0),
        "conductive_fault_zone": dict(dip=45, x0=38, z0=1.5, width=5, lc=0.0),
        "dipping_basement":      dict(dip=30, x0=30, z0=8,  lc=np.log(1500.0/180.0)),
    }
    STEP = {"dip": 1.0, "x0": 1.0, "z0": 0.5, "thick": 0.5, "width": 0.5, "lc": 0.05}

    print(f"transition width wd = {wd:.2f} m, reference noise = {REF_NOISE*100:.0f}%\n")
    print(f"{'family':24s} {'params':28s} {'single':>8s} {'marginal':>9s} {'inflation':>9s} {'worst-corr param'}")
    rows = []
    for fam, p0 in FAM.items():
        keys = list(p0.keys())
        # build Jacobian columns
        Jcols = []
        for k in keys:
            pp = dict(p0); pm = dict(p0)
            pp[k] = p0[k] + STEP[k]; pm[k] = p0[k] - STEP[k]
            gp, _ = forward_log(fam, pp, X, Z, wd, survey, mesh)
            gm, _ = forward_log(fam, pm, X, Z, wd, survey, mesh)
            Jcols.append((gp - gm) / (2 * STEP[k]))
        Jmat = np.array(Jcols).T                       # (N, P)  unit-noise Jacobian
        # profiled metric P_C (unit relative error -> shape ~ I)
        ref = np.exp(np.median([build_lnrho(fam, p0, X, Z, wd)]))
        cinv = np.ones(Jmat.shape[0])                  # homoscedastic unit noise
        s = cinv.sum()
        # F = J^T P_C J ;  P_C v = cinv*v - cinv (cinv@v)/s
        PJ = Jmat * cinv[:, None] - np.outer(cinv, (cinv @ Jmat) / s)
        F = Jmat.T @ PJ                                # (P, P) Fisher, unit noise
        di = keys.index("dip")
        Finv = np.linalg.inv(F + 1e-12 * np.eye(len(keys)))
        sig_marg = np.sqrt(Finv[di, di]) * REF_NOISE
        sig_single = (1.0 / np.sqrt(F[di, di])) * REF_NOISE
        infl = sig_marg / sig_single
        # which parameter trades off most with dip (largest |corr|)
        D = np.sqrt(np.diag(Finv))
        corr = Finv[di] / (D[di] * D)
        corr[di] = 0
        worst = keys[int(np.argmax(np.abs(corr)))]
        rows.append((fam, sig_single, sig_marg, infl, worst, abs(corr).max()))
        print(f"{fam:24s} {','.join(keys):28s} {sig_single:6.2f}d {sig_marg:7.2f}d "
              f"{infl:8.1f}x  {worst} (r={corr[np.argmax(np.abs(corr))]:+.2f})")

    print("\n" + "=" * 70)
    margs = [r[2] for r in rows]
    print(f"MARGINAL dip CRB @3% noise: {min(margs):.1f}deg .. {max(margs):.1f}deg "
          f"(vs single-param {min(r[1] for r in rows):.2f}-{max(r[1] for r in rows):.2f}deg)")
    print(f"trade-off inflation: {min(r[3] for r in rows):.0f}x .. {max(r[3] for r in rows):.0f}x")
    print("=> the dip<->geometry trade-off is the real resolution limit (off-diagonal Fisher).")
    print("=" * 70)

    # figure: single vs marginal per family
    fig, ax = plt.subplots(figsize=(9, 5))
    fams = [r[0] for r in rows]; y = np.arange(len(fams))
    ax.barh(y - 0.2, [r[1] for r in rows], 0.4, label="single-param CRB (geometry known)", color="#9ec5fe")
    ax.barh(y + 0.2, [r[2] for r in rows], 0.4, label="marginal CRB (trade-offs)", color="#1f6feb")
    ax.set_yticks(y); ax.set_yticklabels([f.replace("_", "\n") for f in fams], fontsize=8)
    ax.set_xlabel("CRB dip std-error @3% noise (deg)"); ax.set_xscale("log")
    ax.set_title("ERT dip resolution: single-parameter (optimistic) vs marginal (honest)")
    for r, yy in zip(rows, y):
        ax.text(r[2], yy + 0.2, f" {r[2]:.1f}deg ({r[3]:.0f}x)", va="center", fontsize=8)
    ax.legend(); fig.tight_layout()
    out = HERE / "vcrb_multiparam.png"; fig.savefig(out, dpi=130)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
