"""Exposant de l'aire contributive par tronçon (`column.saturated_area_exponent_from_field`), écrit le 2026-11-25.

Motif : la part de l'apport ruisselée sur aire saturée vaut (θ1/θs1)^b, b uniforme (8 dans la recette). À poids figés, l'optimum de b vaut 4 dans les bassins agricoles à 15-40 %, 6 dans les bassins peu agricoles à peu d'eau libre, 12 dans ceux riches en eau libre, et aucune valeur uniforme ne bat 8 (R672). Le réglage prend b dans la sortie `vsa_exponent` du champ spatial, par tronçon ; une sortie brute nulle rend la valeur de la recette.
"""
import math

import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.spatial.field_network import FIELD_BOUNDS, SpatialParams, _log_center
from meandre.utils import settings

_ENV = "MEANDRE_VSA_CHAMP"


def _params(n, exponent=None):
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(torch.float64).reshape(-1).expand(n).clone()
    if exponent is not None:
        p["vsa_exponent"] = exponent
    return p


def _day(p, theta1, monkeypatch, from_field):
    monkeypatch.setenv("MEANDRE_VSA_B", "8")
    if from_field:
        monkeypatch.setenv(_ENV, "1")
    else:
        monkeypatch.delenv(_ENV, raising=False)
    n = theta1.shape[0]
    f = lambda x: torch.full((n,), float(x), dtype=torch.float64)
    m = bv.BV3C2Clone(n_substep=64)
    m.semi_implicite = True
    out = m(theta1, f(0.30), f(0.30), f(30.0), f(2.0), f(0.0), f(0.0), p)
    return out


def test_field_output_is_declared_and_centred_on_the_recipe():
    names = [f for f in SpatialParams.__dataclass_fields__][:SpatialParams.N_PARAMS]
    assert "vsa_exponent" in names
    lo, hi, scale = FIELD_BOUNDS["vsa_exponent"]
    assert scale == "log10" and lo < 8.0 < hi
    assert _log_center("vsa_exponent") == 8.0
    assert settings.get("field_constraints.log_center_vsa_exponent") == 8.0
    assert settings.get("column.saturated_area_exponent_from_field") is False


def test_exponent_from_field_reproduces_the_uniform_exponent(monkeypatch):
    theta1 = torch.tensor([0.20, 0.30, 0.40], dtype=torch.float64)
    ref = _day(_params(3), theta1, monkeypatch, from_field=False)
    got = _day(_params(3, torch.full((3,), 8.0, dtype=torch.float64)), theta1, monkeypatch, from_field=True)
    for a, b in zip(ref[:4], got[:4]):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_smaller_exponent_runs_off_more_on_its_own_reach(monkeypatch):
    theta1 = torch.full((2,), 0.30, dtype=torch.float64)
    out = _day(_params(2, torch.tensor([4.0, 12.0], dtype=torch.float64)), theta1, monkeypatch, from_field=True)
    surface = out[0]
    assert surface[0] > surface[1]


def test_gradient_is_finite_on_a_dry_surface_layer(monkeypatch):
    theta1 = torch.tensor([0.0, 0.25], dtype=torch.float64)
    b = torch.tensor([6.0, 6.0], dtype=torch.float64, requires_grad=True)
    out = _day(_params(2, b), theta1, monkeypatch, from_field=True)
    g, = torch.autograd.grad(out[0].sum(), b)
    assert torch.isfinite(g).all() and g[1] != 0
