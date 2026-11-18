"""Bancs du profil de température du sol (`column.frost_scheme`), écrits le 2026-11-18.

Le schéma porté du C++ relaxe la température de chaque profondeur vers celle de l'air au taux
explicite Δt·α/(2z)², qui dépasse 1 à 5 cm et diverge au-delà de 2 ; et il multiplie la température
par l'amortissement nival, ce qui la rappelle vers 0 °C à toute profondeur. Le schéma `relaxed` ne
peut ni dépasser l'air ni diverger, et sous la neige le sol garde sa température.
"""
import pytest
import torch

from meandre.hydrotel.frost import Rankinen, n_intervalles
from meandre.utils import settings

N_DEPTH = n_intervalles(3.2, 0.05)


def run(scheme: str, air: torch.Tensor, snow_m: float, alpha: float, start: float = 4.0) -> torch.Tensor:
    """Profils journaliers (jours, profondeurs) d'un nœud pour une série de températures de l'air."""
    settings.override("column.frost_scheme", scheme, force=True)
    try:
        frost = Rankinen()
        profile = torch.full((1, N_DEPTH), start)
        one = torch.ones(1)
        out = []
        for t_air in air:
            profile, _ = frost(t_air * one, t_air * one, snow_m * one, profile, one, one, one, alpha=alpha * one, fs=2.35 * one)
            out.append(profile[0])
        return torch.stack(out)
    finally:
        settings.override("column.frost_scheme", "rankinen", force=True)


def test_explicit_scheme_diverges_above_its_limit():
    """Le constat : à α = 2,6e-7 m2/s, le schéma du C++ diverge à 5 cm sous un air constant."""
    profiles = run("rankinen", torch.full((60,), -10.0), 0.0, 2.6e-7)
    assert not torch.isfinite(profiles[-1, 1]) or abs(float(profiles[-1, 1])) > 1e3


@pytest.mark.parametrize("alpha", [4e-8, 1.6e-7, 2.6e-7, 1e-6])
def test_relaxed_scheme_never_overshoots_the_air(alpha):
    air = torch.tensor([-10.0, 5.0] * 30)
    profiles = run("relaxed", air, 0.0, alpha)
    assert bool(torch.isfinite(profiles).all())
    assert float(profiles[:, 1:].min()) >= -10.0 - 1e-5 and float(profiles[:, 1:].max()) <= 5.0 + 1e-5


def test_soil_keeps_its_heat_under_deep_snow():
    """Sous 0,5 m de neige et −20 °C pendant 30 jours, le sol à 1 m perd moins de 1 °C ; le schéma du C++ le ramène à 0 °C."""
    air = torch.full((30,), -20.0)
    depth_1m = int(round(1.0 / 0.05))
    relaxed = run("relaxed", air, 0.5, 1.6e-7)
    former = run("rankinen", air, 0.5, 1.6e-7)
    assert float(relaxed[-1, depth_1m]) > 3.0
    assert abs(float(former[-1, depth_1m])) < 0.1


def test_bare_soil_still_freezes_from_the_top():
    profiles = run("relaxed", torch.full((60,), -15.0), 0.0, 1.6e-7)
    assert float(profiles[-1, 1]) < -10.0 and float(profiles[-1, 1]) < float(profiles[-1, 10]) < float(profiles[-1, 40])
