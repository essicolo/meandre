"""Bancs de la conduction de chaleur dans le sol (`column.frost_scheme = "conduction"`), écrits le 2026-11-24.

Les schémas `rankinen` et `relaxed` relaxent chaque profondeur vers la température de l'air, sans échange entre profondeurs ni chaleur venue du bas. Mesuré sur la province (R653) : le gel simulé s'approfondit tout l'hiver sous la neige, 44 à 52 cm en mars, et persiste après la fonte, quand une forêt comparable en mesure 6 cm en moyenne. Le schéma `conduction` résout l'équation de la chaleur ∂T/∂t = α ∂²T/∂z² sur le même profil (α en m²/s, diffusivité apparente du champ, chaleur latente comprise), avec en surface la neige comme résistance thermique (λ_neige / hauteur) et à la base un sol profond à température constante, à une profondeur d'amortissement de l'onde annuelle sous le profil.

Références des bancs : solution exacte du demi-espace soumis à un échelon de température de surface, T(z, t) = T_s + (T_i − T_s) erf(z / (2 √(α t))) ; régime permanent de résistances en série sous la neige.
"""
import math

import pytest
import torch

from meandre.hydrotel.frost import Rankinen, n_intervalles
from meandre.utils import settings

DZ = 0.05
N_DEPTH = n_intervalles(3.2, DZ)
ALPHA = 1.6e-7
DAY = 86400.0


def run(scheme: str, air, snow_m, alpha: float = ALPHA, start: float = 4.0, deep: float = 4.0):
    """Profils journaliers (jours, profondeurs) et profondeurs de gel (cm) d'un nœud."""
    settings.override("column.frost_scheme", scheme, force=True)
    settings.override("column.frost_deep_temperature", deep, force=True)
    try:
        frost = Rankinen()
        profile = torch.full((1, N_DEPTH), start)
        one = torch.ones(1)
        profiles, depths = [], []
        for i, t_air in enumerate(air):
            snow = snow_m[i] if torch.is_tensor(snow_m) else snow_m
            profile, depth = frost(t_air * one, t_air * one, snow * one, profile, one, one, one, alpha=alpha * one, fs=2.35 * one)
            profiles.append(profile[0])
            depths.append(float(depth))
        return torch.stack(profiles), depths
    finally:
        settings.override("column.frost_scheme", "rankinen", force=True)
        settings.override("column.frost_deep_temperature", None, force=True)


def exact_step(z: float, days: int, surface: float, start: float) -> float:
    return surface + (start - surface) * math.erf(z / (2.0 * math.sqrt(ALPHA * days * DAY)))


def test_relaxation_schemes_miss_the_exact_diffusion():
    """Le constat : après 20 jours à −10 °C sur sol nu, le schéma relaxed est à plus de 1,5 °C de la solution exacte à 30 cm."""
    profiles, _ = run("relaxed", torch.full((20,), -10.0), 0.0)
    assert abs(float(profiles[-1, 6]) - exact_step(0.30, 20, -10.0, 4.0)) > 1.5


@pytest.mark.parametrize("days", [10, 20, 40])
def test_conduction_follows_the_exact_diffusion(days):
    profiles, _ = run("conduction", torch.full((days,), -10.0), 0.0)
    for index in (2, 4, 6, 8, 12):
        assert float(profiles[-1, index]) == pytest.approx(exact_step(index * DZ, days, -10.0, 4.0), abs=0.5)


def test_steady_state_under_snow_is_a_series_of_resistances():
    """Air à −15 °C, 0,5 m de neige : à l'équilibre, la surface du sol se place entre l'air et le sol profond au prorata des résistances."""
    profiles, _ = run("conduction", torch.full((4000,), -15.0), 0.5)
    frost = Rankinen()
    snow_resistance = 0.5 / settings.get("column.frost_snow_conductivity")
    deep_distance = (N_DEPTH - 1) * DZ + math.sqrt(2.0 * ALPHA / (2.0 * math.pi / (365.25 * DAY)))
    soil_resistance = deep_distance / frost.kt
    expected_surface = -15.0 + (4.0 + 15.0) * snow_resistance / (snow_resistance + soil_resistance)
    assert float(profiles[-1, 0]) == pytest.approx(expected_surface, abs=0.1)
    # Profil linéaire entre la surface et la base.
    middle = (N_DEPTH - 1) // 2
    slope = (float(profiles[-1, -1]) - float(profiles[-1, 0])) / ((N_DEPTH - 1) * DZ)
    assert float(profiles[-1, middle]) == pytest.approx(float(profiles[-1, 0]) + slope * middle * DZ, abs=0.05)


def test_temperatures_stay_between_their_sources():
    air = torch.tensor([-25.0, 8.0] * 40)
    profiles, _ = run("conduction", air, 0.2)
    assert bool(torch.isfinite(profiles).all())
    assert float(profiles.min()) >= -25.0 - 1e-4 and float(profiles.max()) <= 8.0 + 1e-4


def synthetic_winter(peak_snow_m: float):
    """Trois ans d'un air sinusoïdal de −12 °C à la mi-janvier à +20 °C, et d'une neige qui monte de décembre à la mi-mars puis fond pour le 25 avril."""
    days = torch.arange(3 * 365)
    doy = days % 365
    air = 4.0 + 16.0 * torch.sin(2.0 * math.pi * (doy - 110) / 365.0)
    snow = torch.zeros(365)
    for d in range(365):
        if d >= 335:
            snow[d] = peak_snow_m * 0.3 * (d - 335) / 30.0
        elif d < 75:
            snow[d] = peak_snow_m * (0.3 + 0.7 * d / 75.0)
        elif d < 115:
            snow[d] = peak_snow_m * (1.0 - (d - 75) / 40.0)
    return air, snow[doy], doy


def test_frost_recedes_under_deep_snow_and_thaws_after_melt():
    air, snow, doy = synthetic_winter(0.8)
    _, depths = run("conduction", air, snow)
    last_year = {int(d): depths[i] for i, d in enumerate(doy) if i >= 730}
    assert last_year[74] <= last_year[14] + 1.0  # pas plus de gel à la mi-mars, sous 0,8 m de neige, qu'à la mi-janvier
    assert last_year[135] == 0.0  # dégelé le 15 mai, trois semaines après la fin de la fonte


def test_shallow_snow_lets_frost_go_deeper_than_deep_snow():
    air, snow_deep, doy = synthetic_winter(0.8)
    _, snow_thin, _ = synthetic_winter(0.15)
    _, deep = run("conduction", air, snow_deep)
    _, thin = run("conduction", air, snow_thin)
    assert max(thin[730:]) > max(deep[730:]) + 10.0
