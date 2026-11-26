"""Banc du gradient de Darcy entre la couche 3 et la nappe (`groundwater.deep_drainage_gradient = "darcy"`), écrit le 2026-11-25.

Motif : la percolation de la couche 3 était multipliée par une rampe clamp((profondeur de nappe − base du sol) / 0,5 m, 0, 1), une épaisseur de frange capillaire posée à la main. Loi de Darcy entre le milieu de la couche 3 (succion s₃, courbe de van Genuchten) et la nappe (pression nulle) à la distance d : gradient (d − s₃) / d, borné entre 0 (pas de remontée capillaire dans cette version) et 1 (nappe lointaine, gradient unitaire).
"""
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.hydrotel.bv3c2 import vg_psi, vg_through
from meandre.utils import settings
from meandre.vertical import soil_processes as sp

D = torch.float64


def _params(n, distance=None):
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).expand(n).clone()
    f = lambda x: torch.full((n,), float(x), dtype=D)
    for i in (1, 2, 3):
        thr, a = vg_through(p[f"thetas{i}"], f(0.30), f(0.12), f(1.5))
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = f(1.5), thr, a
    p["thetacc3"], p["thetapf3"] = f(0.30), f(0.12)
    p["soil_profile"] = sp.SoilProfile(processes=(sp.SoilProcess(layer=3, kind="percolation", form="PERC_INTERFACE", params={"k_below": 1e-3}),))
    if distance is not None:
        p["water_table_distance_m"] = distance
    return p


def _base_flow(monkeypatch, theta3, distance):
    monkeypatch.setenv("MEANDRE_DRAINAGE_PROFOND_GRADIENT", "darcy")
    n = theta3.shape[0]
    f = lambda x: torch.full((n,), float(x), dtype=D)
    m = bv.BV3C2Clone(n_substep=64)
    m.semi_implicite = True
    return m(f(0.30), f(0.30), theta3, f(0.0), f(0.0), f(0.0), f(0.0), _params(n, distance))[2]


def test_default_keeps_the_ramp():
    assert settings.get("groundwater.deep_drainage_gradient") == "ramp"


def test_distant_water_table_gives_the_unit_gradient(monkeypatch):
    theta3 = torch.tensor([0.40, 0.33], dtype=D)
    far = _base_flow(monkeypatch, theta3, torch.full((2,), 50.0, dtype=D))
    monkeypatch.delenv("MEANDRE_DRAINAGE_PROFOND_GRADIENT")
    n = 2
    f = lambda x: torch.full((n,), float(x), dtype=D)
    m = bv.BV3C2Clone(n_substep=64)
    m.semi_implicite = True
    ref = m(f(0.30), f(0.30), theta3, f(0.0), f(0.0), f(0.0), f(0.0), _params(n))[2]
    assert torch.allclose(far, ref, rtol=0.05)


def test_suction_holds_water_above_a_close_water_table(monkeypatch):
    theta3 = torch.tensor([0.40, 0.25], dtype=D)
    p = _params(2)
    s3 = vg_psi(theta3, p["thetas3"], p["vg_n3"], p["theta_r3"], p["vg_alpha3"])
    d = torch.full((2,), 0.5 * float(s3[0] + s3[1]), dtype=D)
    q = _base_flow(monkeypatch, theta3, d)
    # Nappe à une distance entre les deux succions : la couche humide draine (moins qu'au gradient unitaire), la couche sèche retient toute son eau.
    assert float(s3[0]) < float(d[0]) < float(s3[1])
    assert q[0] > 0.0 and q[1] == 0.0
    # Nappe au milieu de la couche ou au-dessus : aucun drainage vers le bas.
    assert torch.all(_base_flow(monkeypatch, theta3, torch.zeros(2, dtype=D)) == 0.0)
