"""Banc de la neige interceptée par le couvert forestier (`column.canopy_snow_interception`), écrit le 2026-12-01 (audit physique, registre R699).

Avant, seule la pluie était interceptée : la neige passait le couvert sans perte, et sa sublimation dans les cimes, de l'ordre de 10 à 30 % de la neige tombée en forêt boréale (Pomeroy et al. 1998), n'existait pas.
"""
import math

import pytest
import torch

from meandre.utils import settings
from meandre.vertical.hydrotel_column import intercept_snow

D = torch.float64


def t(*v):
    return torch.tensor(v, dtype=D)


def test_default_lets_snow_through():
    assert settings.get("column.canopy_snow_interception") is False


def test_mass_is_conserved_and_bounded():
    """Réservoir + neige au sol = réservoir de la veille + neige du jour ; le réservoir ne dépasse pas I_max ; sans forêt rien n'est retenu."""
    stored, snow, forest = t(0.0, 5.0, 0.0, 14.0), t(10.0, 30.0, 10.0, 8.0), t(0.8, 0.8, 0.0, 1.0)
    new, ground = intercept_snow(stored, snow, forest, 2.0 * forest, t(-5.0, -5.0, -5.0, -5.0), 15.0, 0.0)
    assert torch.allclose(new + ground, stored + snow, atol=1e-12)
    assert bool((new <= 15.0 * forest + 1e-12).all())
    assert float(new[2]) == 0.0 and float(ground[2]) == 10.0


def test_loading_follows_hedstrom_pomeroy():
    """Couvert vide, I_max = 15 mm, forêt entière, 10 mm de neige : I = 15 (1 − exp(−10 / 15)) = 7,30 mm."""
    new, ground = intercept_snow(t(0.0), t(10.0), t(1.0), t(2.0), t(-5.0), 15.0, 0.0)
    assert float(new) == pytest.approx(15.0 * (1.0 - math.exp(-10.0 / 15.0)), rel=1e-12)


def test_thaw_unloads_above_the_rain_capacity():
    new, ground = intercept_snow(t(10.0), t(0.0), t(1.0), t(2.0), t(3.0), 15.0, 0.1)
    assert float(new) == pytest.approx(2.0) and float(ground) == pytest.approx(8.0)
    new, ground = intercept_snow(t(10.0), t(0.0), t(1.0), t(2.0), t(-3.0), 15.0, 0.1)
    assert float(ground) == pytest.approx(0.8)


@pytest.mark.parametrize("value", [None, "0.2"])
def test_ground_melt_is_the_declared_setting(monkeypatch, value):
    """Fonte par la chaleur du sol : 0,5 mm/j d'Hydrotel jusqu'ici en dur, désormais snow.ground_melt_mm_per_day."""
    from meandre.vertical.hydrotel_column import build_static_params
    if value is None:
        monkeypatch.delenv("MEANDRE_FONTE_SOL", raising=False)
    else:
        monkeypatch.setenv("MEANDRE_FONTE_SOL", value)
    p_snow = build_static_params(2, 47.0, 0.05, 0.0, "loam", (0.15, 0.7, 1.2), {"feuillus": 0.6, "conifers": 0.4})[0]
    assert torch.allclose(p_snow["taux_fonte_geo"], torch.full((2,), float(value or 0.5), dtype=D))


def test_snow_interception_constants_are_declared():
    """Capacité de Hedstrom et Pomeroy (1998) et taux de décharge déclarés, lus par la colonne."""
    assert settings.get("column.canopy_snow_capacity_mm") == 15.0
    assert settings.get("column.canopy_snow_unloading_per_day") == 0.1
