"""
CRB dip-resolution probe (the proposed HEADLINE object).

Computes, per structural family, the Cramer-Rao lower bound on the dip estimate:
    F_theta(sigma) = (dg/dtheta)^T P_C (dg/dtheta)        [Fisher information for dip]
    sigma_theta    = 1 / sqrt(F_theta)                    [CRB std-error on dip, degrees]
    dtheta_min     = tau / ||dg/dtheta||_{P_C}            [detection threshold, equiv-class corollary]
where g = ln(forward ERT response), P_C profiles out the unknown background scale,
C = diag(sigma_i^2) from the LaBrecque error model.  dg/dtheta is obtained by central
finite-differencing the forward response holding ALL other model parameters fixed.

Key theoretical prediction to confirm numerically:
  sigma_theta is LINEAR in the data noise level (C = sigma^2 C0 => ||.||_{P_C} = (1/sigma)||.||_{P_C0}),
  with a family-dependent slope.  => "ERT resolves dip to +/- X deg at Y% noise, slope = X/Y."
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forward_models import make_survey_mesh, cell_grids
from RESIS_Pro import ForwardSolver

HERE = Path(__file__).resolve().parent
NOISE_FLOOR = 0.001
PE_TARGET = 0.05
TAU = 2.0 * norm.ppf(1 - PE_TARGET)        # detection threshold ~3.29
DELTA = 1.0                                 # finite-diff step in degrees (central)
NOISE_LEVELS = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.10])

# --- SMOOTH (theta-differentiable) model builders -------------------------------
# Hard cell-masking makes rho a STEP function of dip (mesh staircasing), which
# corrupts dg/dtheta. We blend in LOG-resistivity space with a sigmoid indicator of
# transition width wd = one cell height (the finest interface the mesh can represent).
def _sig(u):
    return 1.0 / (1.0 + np.exp(-np.clip(u, -60, 60)))


def s_band(lr, X, Z, dip, x0, z0, thickness, value, wd):
    top = np.tan(np.radians(dip)) * (X - x0) + z0
    w = _sig((Z - top) / wd) * _sig((top + thickness - Z) / wd)   # smooth band membership
    return lr * (1 - w) + np.log(value) * w


def s_interface(lr, X, Z, dip, x0, z0, shallow, deep, wd):
    b = np.tan(np.radians(dip)) * (X - x0) + z0
    w = _sig((Z - b) / wd)                                        # 1 below boundary
    return np.log(shallow) * (1 - w) + np.log(deep) * w


def s_fault(lr, X, Z, dip, x0, z0, width, value, wd):
    t = np.tan(np.radians(dip))
    dist = np.abs(Z - (t * (X - x0) + z0)) / np.sqrt(1 + t ** 2)
    w = _sig((width / 2 - dist) / wd)                             # 1 inside fault
    return lr * (1 - w) + np.log(value) * w


def s_alluvium(lr, Z, thickness, value, wd):
    w = _sig((thickness - Z) / wd)
    return lr * (1 - w) + np.log(value) * w


def build_model(family, dip, mesh, wd):
    """ln rho(theta), smooth in dip; one family's representative geometry."""
    X, Z = cell_grids(mesh)
    if family == "clean_dipping_layer":
        lr = np.full_like(X, np.log(500.0))
        lr = s_band(lr, X, Z, dip, 30, 2, 5, 45, wd)
    elif family == "covered_dipping_layer":
        lr = np.full_like(X, np.log(700.0))
        lr = s_interface(lr, X, Z, dip, 30, 9, 300, 900, wd)
        lr = s_band(lr, X, Z, dip, 30, 11, 5, 60, wd)
        lr = s_alluvium(lr, Z, 4, 90, wd)
    elif family == "dipping_groundwater":
        lr = np.full_like(X, np.log(450.0))
        lr = s_band(lr, X, Z, dip, 35, 5, 4, 18, wd)
        lr = s_alluvium(lr, Z, 4, 130, wd)
    elif family == "conductive_fault_zone":
        lr = np.full_like(X, np.log(600.0))
        lr = s_fault(lr, X, Z, dip, 38, 1.5, 5, 25, wd)
    elif family == "dipping_basement":
        lr = np.full_like(X, np.log(250.0))
        lr = s_interface(lr, X, Z, dip, 30, 8, 180, 1500, wd)
        lr = s_alluvium(lr, Z, 3, 100, wd)
    else:
        raise ValueError(family)
    return np.exp(lr).ravel()


def forward_log(rho, survey, mesh):
    solver = ForwardSolver(mesh, rho)
    rho_a = solver.compute_data(survey, callback=lambda a, b: None)
    return np.log(np.maximum(rho_a, 1e-6)), rho_a


def profiled_quadratic(v, cinv):
    """v^T P_C v  with P_C = C^-1 - C^-1 1 1^T C^-1/(1^T C^-1 1), diagonal C."""
    s = cinv.sum()
    return float(v @ (cinv * v) - (v @ cinv) ** 2 / s)


def main():
    survey, mesh = make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)
    wd = float(np.median(np.abs(np.diff(mesh.z_cc))))   # one cell height = transition width
    families = ["clean_dipping_layer", "covered_dipping_layer", "dipping_groundwater",
                "conductive_fault_zone", "dipping_basement"]
    base_dip = {"clean_dipping_layer": 25, "covered_dipping_layer": 25,
                "dipping_groundwater": 20, "conductive_fault_zone": 45,
                "dipping_basement": 30}

    print(f"central-diff step = {DELTA} deg, tau(P_e={PE_TARGET}) = {TAU:.3f}, "
          f"transition width wd = {wd:.2f} m\n")
    results = {}
    for fam in families:
        th = base_dip[fam]
        g_p, ra_p = forward_log(build_model(fam, th + DELTA, mesh, wd), survey, mesh)
        g_m, ra_m = forward_log(build_model(fam, th - DELTA, mesh, wd), survey, mesh)
        g_0, ra_0 = forward_log(build_model(fam, th, mesh, wd), survey, mesh)
        J = (g_p - g_m) / (2 * DELTA)                 # dln(rho_a)/dtheta  [per degree]

        # linearity check: compare central-diff at delta and delta/2
        g_p2, _ = forward_log(build_model(fam, th + DELTA / 2, mesh, wd), survey, mesh)
        g_m2, _ = forward_log(build_model(fam, th - DELTA / 2, mesh, wd), survey, mesh)
        J_half = (g_p2 - g_m2) / DELTA
        lin_err = np.linalg.norm(J - J_half) / max(np.linalg.norm(J), 1e-30)

        ref = ra_0
        # unit-noise metric (sigma=1 relative) -> scale later
        # error model shape: sigma_i = sqrt(pct^2 + (floor/ref)^2); at pct=1 -> ~1
        sigma_shape = np.sqrt(1.0 + (NOISE_FLOOR / ref) ** 2)   # ~ all-ones
        cinv0 = 1.0 / sigma_shape ** 2
        Jnorm0 = np.sqrt(profiled_quadratic(J, cinv0))          # ||dg/dtheta||_{P_C0} per unit rel-error

        # at each noise level: C = (pct)^2 * shape ; ||.||_{P_C} = (1/pct)*Jnorm0
        sigma_theta = NOISE_LEVELS / Jnorm0                     # CRB std-error [deg], linear in noise
        dtheta_det = TAU * NOISE_LEVELS / Jnorm0                # detection threshold [deg]
        results[fam] = dict(Jnorm0=Jnorm0, sigma_theta=sigma_theta,
                            dtheta_det=dtheta_det, lin_err=lin_err)

        i3 = int(np.where(NOISE_LEVELS == 0.03)[0][0])
        print(f"{fam:24s} base={th:>2}deg  ||dg/dtheta||_P(unit)={Jnorm0:7.2f}  "
              f"sigma_theta@3%={sigma_theta[i3]:5.2f}deg  "
              f"dtheta_det@3%={dtheta_det[i3]:5.2f}deg  (lin_err={lin_err:.1e})")

    # verdict
    s3 = {f: results[f]["sigma_theta"][2] for f in families}  # @3%
    print("\n" + "=" * 64)
    spread = max(s3.values()) / min(s3.values())
    print(f"CRB dip resolution @3% noise: {min(s3.values()):.2f}deg (best) .. "
          f"{max(s3.values()):.2f}deg (worst), spread {spread:.0f}x across families")
    if spread > 3 and max(s3.values()) < 30:
        print("ALIVE & NON-TRIVIAL: family-dependent dip resolution, finite & quotable.")
    else:
        print("INSPECT: resolution either uniform across families or unrealistically large.")
    print("=" * 64)

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(families)))
    for fam, c in zip(families, colors):
        ax[0].plot(NOISE_LEVELS * 100, results[fam]["sigma_theta"], "o-", color=c,
                   label=f"{fam} (slope {1/results[fam]['Jnorm0']*100:.2f}deg/%)")
    ax[0].set_xlabel("data noise level (%)"); ax[0].set_ylabel("CRB dip std-error  sigma_theta (deg)")
    ax[0].set_title("ERT dip resolution limit (Cramer-Rao)\nlinear in noise, family-dependent slope")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)

    fams_sorted = sorted(families, key=lambda f: s3[f])
    ax[1].barh([f.replace("_", "\n") for f in fams_sorted],
               [s3[f] for f in fams_sorted], color="#1f6feb")
    ax[1].set_xlabel("CRB dip std-error @3% noise (deg)")
    ax[1].set_title("dip resolvability by structure type @3% noise")
    for i, f in enumerate(fams_sorted):
        ax[1].text(s3[f], i, f" {s3[f]:.1f}deg", va="center", fontsize=9)
    fig.tight_layout()
    out = HERE / "vcrb_dip_resolution.png"
    fig.savefig(out, dpi=130)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
