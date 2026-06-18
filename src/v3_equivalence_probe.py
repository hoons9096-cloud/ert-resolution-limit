"""
V3 falsification probe for the ERT discriminability theory (THEORY_SKELETON.md).

Question it answers in one run:
  On the ACTUAL template library, are the pairwise discriminabilities Delta_ij
  non-degenerate, and do they form NON-TRIVIAL equivalence classes that merge as
  noise rises?  If classes are all-separable (== K) or all-collapsed (== 1) at
  realistic noise, the theory is dead.

Method (matches THEORY_SKELETON.md sections 1-3):
  - g_k = ln(forward response of hypothesis H_k)      [RAW log, recomputed]
  - nuisance background scale profiled out:  P_C = C^-1 - C^-1 1 1^T C^-1/(1^T C^-1 1)
  - C = diag(sigma_i^2), sigma_i from LaBrecque error model at a common reference
  - Delta_ij^2 = (g_i - g_j)^T P_C (g_i - g_j)         [Def 2]
  - threshold tau for target Bayes error P_e:  P_e = Phi(-Delta/2) => tau = 2*Phi^-1(1-P_e)
  - indistinguishability graph: edge iff Delta_ij < tau -> connected components = classes [Def 3]
"""
import warnings; warnings.filterwarnings("ignore")
import time
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forward_models import make_survey_mesh
from forward_models import template_models
from RESIS_Pro import ForwardSolver

HERE = Path(__file__).resolve().parent
NOISE_FLOOR = 0.001          # log-domain floor (RESIS_Pro default)
PE_TARGET   = 0.05           # target pairwise Bayes error defining "distinguishable"
TAU = 2.0 * norm.ppf(1.0 - PE_TARGET)   # ~3.29
NOISE_LEVELS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]   # pct_error sweep
REF_NOISE = 0.03             # reference for the diagnostic panels


def raw_log_library(level="paper"):
    """Recompute RAW natural-log responses (cache to npz)."""
    survey, mesh = make_survey_mesh(n_electrodes=30, a=5.0, n_max=6)
    cache = HERE / f"raw_log_library_{level}_ne30_n6.npz"
    tpl = template_models(mesh, level=level)
    fam = np.array([t["family"] for t in tpl])
    dip = np.array([np.nan if t["dip"] is None else float(t["dip"]) for t in tpl])
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["G"], fam, dip, d["ref"]
    print(f"Recomputing raw log responses for {len(tpl)} templates...")
    G = []
    t0 = time.time()
    for i, t in enumerate(tpl, 1):
        solver = ForwardSolver(mesh, t["rho"])
        rho_a = solver.compute_data(survey, callback=lambda j, n: None)
        G.append(np.log(np.maximum(rho_a, 1e-6)))     # natural log
        if i % 25 == 0:
            print(f"  {i}/{len(tpl)}  ({time.time()-t0:.1f}s)")
    G = np.asarray(G, dtype=float)                    # (K, N)
    ref = np.exp(np.median(G, axis=0))                # per-channel reference magnitude
    np.savez_compressed(cache, G=G, ref=ref)
    print(f"  done in {time.time()-t0:.1f}s -> {cache.name}")
    return G, fam, dip, ref


def profiled_metric(C_diag):
    """P_C = C^-1 - C^-1 1 1^T C^-1 / (1^T C^-1 1)  for diagonal C."""
    cinv = 1.0 / C_diag                # (N,)
    s = cinv.sum()
    # P_C as a function: v -> cinv*v - cinv*(cinv@v)/s
    return cinv, s


def delta_matrix(G, sigma):
    """Delta_ij in the scale-profiled metric with C = diag(sigma_i^2)."""
    C_diag = sigma ** 2
    cinv, s = profiled_metric(C_diag)
    K = G.shape[0]
    D = np.zeros((K, K))
    for i in range(K):
        diff = G[i] - G                       # (K, N)
        wd = diff * cinv                       # C^-1 diff
        quad = np.einsum("kn,kn->k", diff, wd) # diff^T C^-1 diff
        corr = (diff @ cinv) ** 2 / s          # scale-profiling correction
        d2 = np.maximum(quad - corr, 0.0)
        D[i] = np.sqrt(d2)
    return D


def n_classes(D, tau):
    K = D.shape[0]
    adj = (D < tau) & ~np.eye(K, dtype=bool)   # indistinguishable pairs
    ncomp, labels = connected_components(csr_matrix(adj), directed=False)
    return ncomp, labels


def main():
    G, fam, dip, ref = raw_log_library("paper")
    K, N = G.shape
    fams = sorted(set(fam))
    sigma_ref = np.sqrt(REF_NOISE**2 + (NOISE_FLOOR / ref) ** 2)
    print(f"\nLibrary: K={K} templates, N={N} data, {len(fams)} families")
    print(f"tau (P_e={PE_TARGET}) = {TAU:.3f}")
    print(f"error-model floor term median: {np.median((NOISE_FLOOR/ref)):.2e}  "
          f"(pct_error dominates -> ~homoscedastic log noise)")

    # ---- noise sweep: how many distinguishable classes survive? ----
    print("\n noise(pct)  n_classes  largest_class  singletons")
    sweep = []
    for pct in NOISE_LEVELS:
        sigma = np.sqrt(pct**2 + (NOISE_FLOOR / ref) ** 2)
        D = delta_matrix(G, sigma)
        ncomp, labels = n_classes(D, TAU)
        sizes = np.bincount(labels)
        sweep.append((pct, ncomp, sizes.max(), int((sizes == 1).sum())))
        print(f"   {pct:4.2f}      {ncomp:4d}/{K}      {sizes.max():4d}        {int((sizes==1).sum()):4d}")

    # ---- reference-noise diagnostics: within vs between family ----
    sigma = sigma_ref
    D = delta_matrix(G, sigma)
    iu = np.triu_indices(K, 1)
    same = fam[iu[0]] == fam[iu[1]]
    within = D[iu][same]
    between = D[iu][~same]
    ncomp_ref, labels_ref = n_classes(D, TAU)
    print(f"\n--- at reference noise {REF_NOISE*100:.0f}% ---")
    print(f"within-family   Delta: median={np.median(within):.2f}  "
          f"%indistinct(<tau)={(within<TAU).mean()*100:.0f}%")
    print(f"between-family  Delta: median={np.median(between):.2f}  "
          f"%distinct(>tau)={(between>TAU).mean()*100:.0f}%")
    print(f"equivalence classes: {ncomp_ref}/{K}")
    # family purity of classes
    pure = 0
    for c in range(ncomp_ref):
        members = np.where(labels_ref == c)[0]
        if len(set(fam[members])) == 1:
            pure += 1
    print(f"single-family classes: {pure}/{ncomp_ref}")

    # ---- verdict ----
    print("\n" + "=" * 60)
    mid = [s for s in sweep if 1 < s[1] < K]
    sep_realistic = within.mean() < between.mean()
    if ncomp_ref >= K:
        verdict = "DEAD: all separable at realistic noise -> theory says nothing"
    elif ncomp_ref <= 1:
        verdict = "DEAD: all collapsed at realistic noise -> nothing rankable"
    elif sep_realistic and len(mid) >= 3:
        verdict = ("ALIVE: non-trivial classes; within-family < between-family; "
                   "classes merge with noise -> theory has teeth")
    else:
        verdict = "AMBIGUOUS: inspect panels"
    print("VERDICT:", verdict)
    print("=" * 60)

    # ---- figure ----
    order = np.argsort(fam, kind="stable")
    Dord = D[np.ix_(order, order)]
    fam_ord = fam[order]
    bounds = [0] + [i for i in range(1, K) if fam_ord[i] != fam_ord[i-1]] + [K]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    im = ax[0].imshow(np.minimum(Dord, 3*TAU), cmap="viridis", origin="upper")
    for b in bounds[1:-1]:
        ax[0].axhline(b-0.5, color="w", lw=0.6); ax[0].axvline(b-0.5, color="w", lw=0.6)
    ax[0].set_title(f"Delta_ij (scale-profiled), noise={REF_NOISE*100:.0f}%\n"
                    f"family-block ordering, K={K}")
    fig.colorbar(im, ax=ax[0], fraction=0.046, label="Delta (capped 3 tau)")

    ax[1].hist(within, bins=40, alpha=0.7, label="within-family", density=True, color="#d1495b")
    ax[1].hist(between, bins=40, alpha=0.6, label="between-family", density=True, color="#1f6feb")
    ax[1].axvline(TAU, color="k", ls="--", label=f"tau={TAU:.2f} (P_e={PE_TARGET})")
    ax[1].set_xlabel("Delta_ij"); ax[1].set_ylabel("density")
    ax[1].set_title(f"discriminability split @ {REF_NOISE*100:.0f}% noise"); ax[1].legend()

    pcts = [s[0]*100 for s in sweep]; ncl = [s[1] for s in sweep]
    ax[2].plot(pcts, ncl, "o-", color="#2b8a3e")
    ax[2].axhline(K, color="gray", ls=":", label=f"K={K} (all separable)")
    ax[2].axhline(len(fams), color="orange", ls=":", label=f"{len(fams)} families")
    ax[2].axhline(1, color="red", ls=":", label="1 (all collapsed)")
    ax[2].set_xlabel("noise level (%)"); ax[2].set_ylabel("# ERT equivalence classes")
    ax[2].set_title("classes merge as noise rises"); ax[2].legend(); ax[2].set_ylim(0, K*1.05)

    fig.tight_layout()
    out = HERE / "v3_equivalence_classes.png"
    fig.savefig(out, dpi=130)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
