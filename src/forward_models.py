#!/usr/bin/env python3
"""
forward_models.py -- self-contained synthetic-model builders for the
Cramer-Rao resolution-limit paper.

This module collects, VERBATIM, only the survey/mesh and geological-model
builder helpers that the paper's reproducibility scripts actually call.  The
originals live in `geo_synthetic_benchmark.py` and `geo_hypothesis_matching.py`
in the parent RESIS Pro project, but those files import heavy, unrelated
machine-learning / hypothesis-matching machinery at module import time.  None of
that is needed to reproduce the paper, so the relevant builders are reproduced
here with dependencies limited to `RESIS_Pro` and `numpy`.

Functions
---------
make_survey_mesh        : dipole-dipole survey + 2.5-D FDM mesh
cell_grids              : (X, Z) cell-centre meshgrid
add_dipping_band        : insert a dipping conductive/resistive band
add_dipping_interface   : insert a dipping two-layer interface
add_fault_zone          : insert a dipping fault zone of finite width
add_alluvium            : insert a flat surface (alluvial) cover
add_lens                : insert an elliptical lens
add_channel             : insert a buried parabolic channel
new_rho                 : uniform-resistivity model vector
normalized_log_response : median/std-normalised log10 apparent-resistivity
template_models         : library of synthetic template models (equivalence probe)
"""
import numpy as np

from RESIS_Pro import DipDipSurvey, Mesh2D, ForwardSolver  # noqa: F401


# ---------------------------------------------------------------------------
# Survey / mesh and geometry helpers
# (verbatim from geo_synthetic_benchmark.py)
# ---------------------------------------------------------------------------
def make_survey_mesh(n_electrodes=30, a=5.0, n_max=6):
    elec_x = np.arange(n_electrodes) * a
    survey = DipDipSurvey(
        a=a,
        n_electrodes=n_electrodes,
        n_max=n_max,
        electrode_x=elec_x,
        array_type="dipole-dipole",
    )
    mesh = Mesh2D(survey, depth_factor=2.5, dx_factor=0.25)
    return survey, mesh


def cell_grids(mesh):
    X, Z = np.meshgrid(mesh.x_cc, mesh.z_cc)
    return X, Z


def add_dipping_band(rho, mesh, dip_deg, x0, z0, thickness, value, side="below"):
    X, Z = cell_grids(mesh)
    top = np.tan(np.radians(dip_deg)) * (X - x0) + z0
    if side == "below":
        mask = (Z >= top) & (Z <= top + thickness)
    else:
        mask = (Z <= top) & (Z >= top - thickness)
    rho[mask.ravel()] = value
    return mask


def add_dipping_interface(rho, mesh, dip_deg, x0, z0, shallow_value, deep_value):
    X, Z = cell_grids(mesh)
    boundary = np.tan(np.radians(dip_deg)) * (X - x0) + z0
    rho[:] = shallow_value
    rho[(Z >= boundary).ravel()] = deep_value
    return boundary


def add_fault_zone(rho, mesh, dip_deg, x0, z0, width, value):
    X, Z = cell_grids(mesh)
    line = np.tan(np.radians(dip_deg)) * (X - x0) + z0
    distance = np.abs(Z - line) / np.sqrt(1 + np.tan(np.radians(dip_deg)) ** 2)
    mask = distance <= width / 2
    rho[mask.ravel()] = value
    return mask


def add_alluvium(rho, mesh, thickness, value):
    _, Z = cell_grids(mesh)
    mask = Z <= thickness
    rho[mask.ravel()] = value
    return mask


def add_lens(rho, mesh, xc, zc, rx, rz, value):
    X, Z = cell_grids(mesh)
    mask = ((X - xc) / rx) ** 2 + ((Z - zc) / rz) ** 2 <= 1.0
    rho[mask.ravel()] = value
    return mask


def add_channel(rho, mesh, xc, zc, width, depth, value):
    X, Z = cell_grids(mesh)
    base = zc + depth * ((X - xc) / width) ** 2
    mask = (np.abs(X - xc) <= width) & (Z >= base - 3.0) & (Z <= base + 5.0)
    rho[mask.ravel()] = value
    return mask


# ---------------------------------------------------------------------------
# Template / response helpers
# (verbatim from geo_hypothesis_matching.py)
# ---------------------------------------------------------------------------
def normalized_log_response(rho_a):
    x = np.log10(np.maximum(np.asarray(rho_a, dtype=float), 1.0))
    med = np.median(x)
    scale = np.std(x)
    if scale < 1e-8:
        scale = 1.0
    return (x - med) / scale


def new_rho(mesh, value):
    return np.full(mesh.n_cells, float(value), dtype=float)


def template_models(mesh, level="standard"):
    templates = []

    def add(name, family, dip, rho, expected, params=None):
        templates.append({
            "name": name,
            "family": family,
            "dip": None if dip is None else float(dip),
            "expected": expected,
            "rho": rho,
            "params": params or {},
        })

    dips = [5, 10, 15, 20, 25, 30, 35, 45, 55, 65]
    if level == "paper":
        clean_geoms = [(30, 2, 5), (35, 3, 7), (45, 2, 6), (55, 2, 8)]
        covered_geoms = [(30, 9, 5, 4), (35, 10, 6, 6), (45, 9, 8, 6), (55, 11, 6, 8)]
        groundwater_geoms = [(35, 5, 4), (42, 6, 5), (52, 5, 7)]
        fault_geoms = [(38, 1.5, 5), (48, 1.5, 7), (58, 2.5, 8)]
        basement_geoms = [(30, 8, 3), (35, 9, 4), (45, 10, 5)]
    else:
        clean_geoms = [(35, 3, 7)]
        covered_geoms = [(35, 10, 6, 6)]
        groundwater_geoms = [(42, 6, 5)]
        fault_geoms = [(48, 1.5, 7)]
        basement_geoms = [(35, 9, 4)]

    for dip in dips:
        for x0, z0, thick in clean_geoms:
            rho = new_rho(mesh, 500)
            add_dipping_band(rho, mesh, dip, x0=x0, z0=z0, thickness=thick, value=45)
            add(f"clean_layer_{dip}_x{x0}_t{thick}", "clean_dipping_layer", dip, rho,
                "dipping layer", {"x0": x0, "z0": z0, "thick": thick})

        for x0, z0, thick, cover in covered_geoms:
            rho = new_rho(mesh, 700)
            add_dipping_interface(rho, mesh, dip, x0=x0, z0=z0, shallow_value=300, deep_value=900)
            add_dipping_band(rho, mesh, dip, x0=x0, z0=z0 + 2, thickness=thick, value=60)
            add_alluvium(rho, mesh, thickness=cover, value=90)
            add(f"covered_layer_{dip}_x{x0}_c{cover}_t{thick}", "covered_dipping_layer",
                dip, rho, "covered dipping layer",
                {"x0": x0, "z0": z0, "thick": thick, "cover": cover})

        for x0, z0, thick in groundwater_geoms:
            rho = new_rho(mesh, 450)
            add_dipping_band(rho, mesh, dip, x0=x0, z0=z0, thickness=thick, value=18)
            add_alluvium(rho, mesh, thickness=4, value=130)
            add(f"groundwater_path_{dip}_x{x0}_t{thick}", "dipping_groundwater",
                dip, rho, "dipping groundwater",
                {"x0": x0, "z0": z0, "thick": thick})

        for x0, z0, width in fault_geoms:
            rho = new_rho(mesh, 600)
            add_fault_zone(rho, mesh, dip, x0=x0, z0=z0, width=width, value=25)
            add(f"fault_zone_{dip}_x{x0}_w{width}", "conductive_fault_zone",
                dip, rho, "conductive fault zone",
                {"x0": x0, "z0": z0, "width": width})

        if dip <= 35:
            for x0, z0, cover in basement_geoms:
                rho = new_rho(mesh, 250)
                add_dipping_interface(rho, mesh, dip, x0=x0, z0=z0,
                                      shallow_value=180, deep_value=1500)
                add_alluvium(rho, mesh, thickness=cover, value=100)
                add(f"basement_interface_{dip}_x{x0}_c{cover}", "dipping_basement",
                    dip, rho, "dipping basement",
                    {"x0": x0, "z0": z0, "cover": cover})

    X, _ = cell_grids(mesh)

    rho = new_rho(mesh, 450)
    rho[X.ravel() > 72] = 1200
    rho[X.ravel() <= 72] = 180
    add_alluvium(rho, mesh, thickness=5, value=90)
    add("vertical_block_boundary", "vertical_block_boundary", None, rho, "vertical block boundary")

    rho = new_rho(mesh, 500)
    add_lens(rho, mesh, xc=70, zc=14, rx=25, rz=6, value=20)
    add_alluvium(rho, mesh, thickness=4, value=110)
    add("groundwater_lens", "groundwater_lens", None, rho, "groundwater lens")

    rho = new_rho(mesh, 700)
    add_channel(rho, mesh, xc=70, zc=7, width=32, depth=7, value=45)
    add_alluvium(rho, mesh, thickness=3, value=120)
    add("buried_channel", "buried_channel", None, rho, "buried conductive channel")

    rho = new_rho(mesh, 500)
    add_dipping_band(rho, mesh, 20, x0=28, z0=5, thickness=5, value=35)
    add_fault_zone(rho, mesh, 55, x0=82, z0=2, width=6, value=25)
    add_alluvium(rho, mesh, thickness=5, value=100)
    add("composite_groundwater_fault", "composite", None, rho, "composite groundwater/fault")

    return templates
