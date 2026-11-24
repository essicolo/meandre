"""Banc de l'aire saturée de TOPMODEL (`column.saturated_area_model = "topmodel"`), écrit le 2026-11-24.

Motif (R447, R525, R657) : la réponse des épisodes observés croît avec l'humidité antérieure du bassin (pente 0,64 sur le débit de la veille, 0,61 pour un LSTM témoin) ; meandre n'en rend que 0,23, parce que son aire saturée suit l'humidité de la couche de surface. Avec TOPMODEL, la part saturée d'un tronçon vaut 1 − Φ(D / (m σ)) : D le déficit de stockage des couches désignées (mm), m la décroissance de la transmissivité (mm), σ l'écart-type de l'indice topographique du tronçon. Référence : Beven et Kirkby (1979), forme normale de la distribution de l'indice.
"""
import math

import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.utils import settings

N = 4
RAIN_MM = 20.0
KEYS = {"column.saturated_area_model": "theta1", "column.topmodel_store": "layers23", "column.topmodel_m_mm": 7.0}


def one_rain_day(model: str, fraction2: float, fraction3: float, fraction1: float = 0.6, store: str = "layers23", sd: float = 3.0):
    settings.override("column.saturated_area_model", model, force=True)
    settings.override("column.topmodel_store", store, force=True)
    try:
        p = bv.make_params("loam", "loam", "loam")
        for key in list(p):
            if torch.is_tensor(p[key]) and p[key].ndim == 0:
                p[key] = p[key].expand(N).clone()
        p["twi_sd"] = torch.full((N,), sd)
        soil = bv.BV3C2Clone(n_substep=1200)
        before = [fraction1 * p["thetas1"], fraction2 * p["thetas2"], fraction3 * p["thetas3"]]
        out = soil(before[0], before[1], before[2], torch.full((N,), RAIN_MM), torch.zeros(N), torch.zeros(N), torch.zeros(N), p)
        return p, before, out
    finally:
        for k, v in KEYS.items():
            settings.override(k, v, force=True)


def expected_share(p, before, layers=(2, 3), sd=3.0):
    deficit = sum(float(((p[f"thetas{k}"] - before[k - 1]) * p[f"z{k}"] * 1000.0).mean()) for k in layers)
    return 0.5 * math.erfc(deficit / (7.0 * sd * math.sqrt(2.0)))


def test_default_is_unchanged():
    assert settings.get("column.saturated_area_model") == "theta1"


def test_saturated_layers_send_half_the_rain_to_the_surface():
    """Déficit nul : la nappe affleure sur la moitié du tronçon, la moitié de la pluie y ruisselle."""
    p, before, out = one_rain_day("topmodel", 1.0, 1.0)
    assert expected_share(p, before) == pytest.approx(0.5)
    assert float(out[0].mean()) >= 0.5 * RAIN_MM * float(p["fsa"].mean()) - 0.05


def test_share_follows_the_deep_layers_not_the_surface_layer():
    _, _, wet_deep = one_rain_day("topmodel", 0.99, 0.99, fraction1=0.3)
    _, _, dry_deep = one_rain_day("topmodel", 0.6, 0.6, fraction1=0.95)
    assert float(wet_deep[0].mean()) > float(dry_deep[0].mean())


def test_share_matches_the_normal_law():
    p, before, out = one_rain_day("topmodel", 0.99, 0.995)
    share = expected_share(p, before)
    assert 0.01 < share < 0.5
    _, _, none = one_rain_day("topmodel", 0.3, 0.3)
    added = float(out[0].mean()) - float(none[0].mean())
    assert added == pytest.approx(share * RAIN_MM * float(p["fsa"].mean()), rel=0.1)


def test_wider_topography_saturates_more_at_the_same_deficit():
    _, _, narrow = one_rain_day("topmodel", 0.99, 0.995, sd=1.5)
    _, _, wide = one_rain_day("topmodel", 0.99, 0.995, sd=6.0)
    assert float(wide[0].mean()) > float(narrow[0].mean())


@pytest.mark.parametrize("fractions", [(1.0, 1.0), (0.99, 0.995), (0.6, 0.6)])
def test_water_is_conserved(fractions):
    p, before, out = one_rain_day("topmodel", *fractions)
    stock = lambda t: sum(t[i] * p[f"z{i + 1}"] for i in range(3)) * 1000.0
    stored = p["fsa"] * (stock(out[4]) - stock(before))
    produced = out[0] + out[1] + out[2]
    assert torch.allclose(stored + produced, torch.full((N,), RAIN_MM), atol=0.05), f"écart {float((stored + produced - RAIN_MM).abs().max()):.3f} mm"
