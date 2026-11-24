"""Banc du seuil de neige de la porte de gel (`column.frozen_gate_snow_cutoff_mm`), écrit le 2026-11-24.

Le clone ne ferme le sol gelé que sous moins de 10 mm d'équivalent en eau de neige. Le module de gel tient déjà compte de l'isolation du manteau : la neige est comptée deux fois, et la pluie d'un redoux s'infiltre dans un sol gelé dès qu'il est couvert. Mesuré sur la province le 2026-11-24 : les jours de montée d'hiver, le sol du modèle est gelé sur 26 à 31 cm et 12 à 29 % seulement de l'eau reçue ruisselle hors du sud. Le seuil était écrit en dur ; le réglage le déclare, et son défaut de 10 mm redonne le clone.
"""
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.utils import settings

N = 4
RAIN_MM = 20.0
FROST_CM = 30.0
KEY = "column.frozen_gate_snow_cutoff_mm"


def one_rain_day(cutoff_mm: float, swe_mm: float, frost_cm: float = FROST_CM):
    """Une pluie de 20 mm en un jour, sans évaporation, sur un loam à mi-saturation, gelé ou non, sous un manteau donné."""
    settings.override(KEY, cutoff_mm, force=True)
    try:
        p = bv.make_params("loam", "loam", "loam")
        for key in list(p):
            if torch.is_tensor(p[key]) and p[key].ndim == 0:
                p[key] = p[key].expand(N).clone()
        soil = bv.BV3C2Clone(n_substep=1200, frozen_gate_continuous=True)
        before = [0.6 * p["thetas1"], 0.6 * p["thetas2"], 0.6 * p["thetas3"]]
        out = soil(before[0], before[1], before[2], torch.full((N,), RAIN_MM), torch.zeros(N), torch.full((N,), frost_cm), torch.full((N,), swe_mm), p)
        return p, before, out
    finally:
        settings.override(KEY, 10.0, force=True)


def surface_mm(out) -> float:
    return float(out[0].mean())


def test_default_reproduces_the_clone_rule():
    """Le constat : au seuil de 10 mm, un sol gelé sous 50 mm de neige infiltre comme un sol non gelé."""
    assert settings.get(KEY) == 10.0
    _, _, frozen_under_snow = one_rain_day(10.0, swe_mm=50.0)
    _, _, unfrozen_under_snow = one_rain_day(10.0, swe_mm=50.0, frost_cm=0.0)
    assert torch.equal(frozen_under_snow[0], unfrozen_under_snow[0])


def test_gate_acts_under_snow_when_cutoff_is_raised():
    """Seuil relevé au-dessus du manteau : la pluie sur sol gelé ruisselle, comme sans neige."""
    _, _, clone = one_rain_day(10.0, swe_mm=50.0)
    _, _, raised = one_rain_day(1.0e9, swe_mm=50.0)
    _, _, bare = one_rain_day(10.0, swe_mm=5.0)
    assert surface_mm(raised) > surface_mm(clone) + 0.5 * RAIN_MM
    assert torch.allclose(raised[0], bare[0])


def test_cutoff_changes_nothing_without_frost_or_under_thin_snow():
    _, _, a = one_rain_day(10.0, swe_mm=50.0, frost_cm=0.0)
    _, _, b = one_rain_day(1.0e9, swe_mm=50.0, frost_cm=0.0)
    assert torch.equal(a[0], b[0])
    _, _, c = one_rain_day(10.0, swe_mm=5.0)
    _, _, d = one_rain_day(1.0e9, swe_mm=5.0)
    assert torch.equal(c[0], d[0])


@pytest.mark.parametrize("cutoff_mm", [10.0, 1.0e9])
def test_water_is_conserved(cutoff_mm):
    p, before, out = one_rain_day(cutoff_mm, swe_mm=50.0)
    stock = lambda t: sum(t[i] * p[f"z{i + 1}"] for i in range(3)) * 1000.0
    # Le stock est celui de la part de sol du tronçon (fsa) ; la pluie tombée sur l'eau et l'imperméable ruisselle sans passer par le sol.
    stored = p["fsa"] * (stock(out[4]) - stock(before))
    produced = out[0] + out[1] + out[2]
    assert torch.allclose(stored + produced, torch.full((N,), RAIN_MM), atol=0.05), f"écart {float((stored + produced - RAIN_MM).abs().max()):.3f} mm"
