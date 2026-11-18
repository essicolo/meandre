"""Banc de la conductivité entre deux couches de sol (`column.interlayer_conductivity`), écrit le 2026-11-18.

Le clone prend la conductivité de la couche la plus conductrice : sous un sable humide, une argile
reçoit l'eau à la vitesse du sable et ne freine jamais la descente. Deux couches en série se
comportent comme deux résistances : la moyenne harmonique laisse gouverner la moins perméable.
"""
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.utils import settings

N = 4


def one_wet_day(mode: str):
    """Un jour sans pluie ni évaporation : sable proche de la saturation sur une argile à mi-saturation."""
    settings.override("column.interlayer_conductivity", mode, force=True)
    try:
        p = bv.make_params("sand", "sand", "clay")
        for key in list(p):
            if torch.is_tensor(p[key]) and p[key].ndim == 0:
                p[key] = p[key].expand(N).clone()
        soil = bv.BV3C2Clone(n_substep=1200)
        before = [0.95 * p["thetas1"], 0.95 * p["thetas2"], 0.5 * p["thetas3"]]
        out = soil(before[0], before[1], before[2], torch.zeros(N), torch.zeros(N), torch.zeros(N), torch.zeros(N), p)
        return p, before, out
    finally:
        settings.override("column.interlayer_conductivity", "max", force=True)


def gain_of_layer_3_mm(p, before, out) -> float:
    return float(((out[4][2] - before[2]) * p["z3"] * 1000.0).mean())


def test_clay_does_not_brake_under_the_clone_rule():
    """Le constat : avec le maximum, l'argile reçoit en un jour bien plus que sa propre conductivité ne laisse passer."""
    p, before, out = one_wet_day("max")
    clay_mm_per_day = float(p["ks3"].mean()) * 24.0 * 1000.0
    assert gain_of_layer_3_mm(p, before, out) > 5.0 * clay_mm_per_day


def test_clay_governs_under_the_harmonic_mean():
    p, before, out = one_wet_day("harmonic")
    p_max, before_max, out_max = one_wet_day("max")
    assert 0.0 < gain_of_layer_3_mm(p, before, out) < 0.2 * gain_of_layer_3_mm(p_max, before_max, out_max)


@pytest.mark.parametrize("mode", ["max", "harmonic"])
def test_water_is_conserved(mode):
    p, before, out = one_wet_day(mode)
    stock = lambda t: sum(t[i] * p[f"z{i + 1}"] for i in range(3)) * 1000.0
    produced = (out[0] + out[1] + out[2]) / p["fsa"]  # la production est rapportée au tronçon, le stock à sa part de sol
    assert torch.allclose(stock(before), stock(out[4]) + produced, atol=0.05), f"écart {float((stock(before) - stock(out[4]) - produced).abs().max()):.3f} mm"
