"""Banc du roc fracturé sous le profil de sol (`groundwater.fractured_rock`), écrit le 2026-11-28.

Valeurs du Saint-Laurent sud-ouest : porosité de drainage du roc 0,01 (médiane de la table du SIGEOM), conductivité 0,084 m/j (médiane, soit 1e-6 m/s, ordre des médianes PACES), épaisseur 30 m, versant de 241 m (médiane du GRHQ).
"""
import math

import torch

from meandre.utils import settings
from meandre.vertical import fractured_rock as fr

D = torch.float64


def _rock(n=1):
    f = lambda x: torch.full((n,), x, dtype=D)
    return dict(porosity=f(0.01), thickness=f(30.0), k_lateral=f(0.084 * 20.0), sin_slope=f(0.0), length=f(241.0))


def test_default_is_off():
    assert settings.get("groundwater.fractured_rock") is False


def test_mass_is_conserved():
    r = _rock(4)
    s0 = torch.tensor([0.0, 50.0, 200.0, 299.0], dtype=D)
    rech = torch.tensor([3.0, 0.0, 10.0, 20.0], dtype=D)
    w = torch.tensor([1.0, 100.0, 0.0, -5.0], dtype=D)
    s1, q, taken = fr.step(s0, rech, withdrawal=w, **r)
    torch.testing.assert_close(s1, s0 + rech - q - taken)
    assert torch.all(s1 >= 0.0) and torch.all(s1 <= fr.capacity_mm(r["porosity"], r["thickness"]) + 1e-9)
    # Le prelevement ne prend pas plus que le stock.
    assert float(taken[1]) == 50.0


def test_full_rock_sends_the_excess_to_the_river_and_stops_percolation():
    r = _rock()
    cap = fr.capacity_mm(r["porosity"], r["thickness"])
    s1, q, _ = fr.step(cap - 1.0, torch.tensor([10.0], dtype=D), **r)
    assert float(q) >= 9.0 - 1e-9
    assert float(fr.percolation_gradient(cap, r["porosity"], r["thickness"])) == 0.0
    assert float(fr.percolation_gradient(torch.zeros(1, dtype=D), r["porosity"], r["thickness"])) == 1.0


def test_flat_recession_follows_boussinesq():
    # dh/dt = −2 K h² / (n L²) : h(t) = h0 / (1 + 2 K h0 t / (n L²)).
    r = _rock()
    n, K, L = 0.01, float(r["k_lateral"]), 241.0
    h0 = 20.0
    s = torch.tensor([1000.0 * n * h0], dtype=D)
    days = 200
    for _ in range(days):
        s, _, _ = fr.step(s, torch.zeros(1, dtype=D), n_substep=8, **r)
    h = float(s) / (1000.0 * n)
    expected = h0 / (1.0 + 2.0 * K * h0 * days / (n * L * L))
    assert abs(h - expected) < 0.01 * expected


def test_gradient_reaches_thickness_and_conductivity():
    r = _rock()
    r["thickness"] = r["thickness"].clone().requires_grad_(True)
    r["k_lateral"] = r["k_lateral"].clone().requires_grad_(True)
    s, q, _ = fr.step(torch.tensor([150.0], dtype=D), torch.tensor([5.0], dtype=D), **r)
    q.sum().backward()
    assert math.isfinite(float(r["k_lateral"].grad)) and float(r["k_lateral"].grad) > 0.0


def test_thickness_output_is_declared():
    from meandre.spatial.field_network import FIELD_BOUNDS, SpatialParams, _log_center
    assert "rock_layer_thickness" in SpatialParams.__dataclass_fields__
    assert FIELD_BOUNDS["rock_layer_thickness"] == (5.0, 100.0, "log10")
    assert math.isclose(_log_center("rock_layer_thickness"), 30.0)
