# A Cramér–Rao resolution limit for structural-parameter estimation in ERT

Reproducibility code for the paper

> **A Cramér–Rao resolution limit for structural-parameter estimation in electrical resistivity tomography**
> Junghoon Choi, GEOINNOVATION Co., Ltd. (2026)

## Abstract

For 2.5-D electrical resistivity tomography (ERT) we derive a Cramér–Rao
lower bound (CRB) on the variance of a structural parameter — the dip angle
of a subsurface feature — estimated from dipole–dipole apparent-resistivity
data. The bound is computed from the Fisher information of the validated
2.5-D finite-difference forward solver and is shown, by Monte-Carlo
simulation, to be *achieved* by the maximum-likelihood estimator under the
correct forward model (realised/CRB ratio ≈ 1.0). The central result is that
**the realised accuracy of dip estimation is dominated by model error, not by
measurement noise**: under realistic geometry mis-specification the
root-mean-square error of the dip estimate exceeds the CRB floor by roughly
one order of magnitude (≈ 6×–25× across structural families). The CRB is
therefore a genuine but optimistic floor; structural resolution in practice
is set by the dip ↔ geometry trade-off (off-diagonal Fisher information) and
by model-error bias.

## What this is

This repository contains the self-contained code that produces every
quantitative result and figure in the paper. It bundles the validated 2.5-D
finite-difference forward solver (`src/RESIS_Pro.py`) together with the
synthetic-model builders (`src/forward_models.py`) and the seven analysis
scripts. It is **reproducibility code**, not a general-purpose inversion
package.

## Requirements

- Python ≥ 3.9
- `numpy`, `scipy`, `matplotlib`
- `numba` is **optional** — if present it JIT-accelerates the forward-solver
  Jacobian, but the code runs correctly without it.

```bash
pip install -r requirements.txt
```

## Reproduce

All scripts live in `src/` and must be run from inside `src/` so the local
imports (`forward_models`, `RESIS_Pro`, and the cross-imports between the
analysis scripts) resolve. Run headless with the Agg backend:

```bash
cd src
MPLBACKEND=Agg python3 <script>.py
```

Figures are written to `src/figures/`; expensive arrays are cached to `.npz`
files next to the scripts. The figure scripts take roughly 40–120 s because
each performs many forward solves.

| Script | Produces |
|--------|----------|
| `vcrb_dip_resolution.py` | **CRB validation** — single-parameter dip CRB σ_θ per structural family at 3 % noise (≈ 0.14°–0.50°), with linearity checks. |
| `vcrb_multiparam.py` | **Multi-parameter (marginal) CRB** — dip CRB after marginalising over geometry/contrast nuisance parameters; trade-off inflation (1×–3×) and worst-correlated parameter. |
| `monte_carlo_realized.py` | **CRB achievement + ζ calibration** — Monte-Carlo realised dip variance vs CRB (ratio ≈ 1.0), χ²-calibration of the ζ statistic (ζ_med ≈ ν), and the model-error RMSE ≫ CRB result. |
| `ablation_and_validation.py` | **Ablation** — decomposes the model-error dip bias into geometry vs contrast contributions and confirms realised/CRB ∈ [0.99, 1.01]. |
| `v3_equivalence_probe.py` | **Equivalence classes** — clusters the synthetic template library by indistinguishability under noise; within-family vs between-family separability and class merging with increasing noise. |
| `make_figures.py` | **Main figures** — Fig1 (sensitivity), Fig2 (CRB vs noise), Fig3 (trade-off), Fig4/Fig4b (Monte-Carlo + ζ), Fig5 (equivalence). |
| `make_figures_extended.py` | **Extended figures** — Fig6 (kernels), Fig7 (differentiability), Fig8 (misfit/Fisher), Fig9 (distributions), Fig10 (bias sweep), Fig11 (error budget). |

`make_figures*.py` reuse the validated builders from the other scripts (no new
physics).

## Layout

```
github_repo/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
└── src/
    ├── RESIS_Pro.py            # validated 2.5-D FDM forward solver
    ├── forward_models.py       # synthetic-model builders (numpy + RESIS_Pro only)
    ├── vcrb_dip_resolution.py
    ├── vcrb_multiparam.py
    ├── monte_carlo_realized.py
    ├── ablation_and_validation.py
    ├── v3_equivalence_probe.py
    ├── make_figures.py
    └── make_figures_extended.py
```

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 Junghoon Choi / GEOINNOVATION Co., Ltd.
