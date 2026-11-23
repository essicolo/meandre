"""Banc de la conductivité entre deux couches de sol (`column.interlayer_conductivity`), écrit le 2026-11-18.

Le clone prend la conductivité de la couche la plus conductrice : sous un sable humide, une argile
reçoit l'eau à la vitesse du sable et ne freine jamais la descente. Deux couches en série se
comportent comme deux résistances : la moyenne harmonique laisse gouverner la moins perméable.

Complément du 2026-11-23. La moyenne harmonique vaut pour deux couches saturées. Entre une couche humide et une couche sèche de même texture, elle laisse gouverner la couche sèche, alors que l'eau y entre par un front d'humectation : le flux de référence, écoulement permanent de Darcy-Buckingham intégré finement entre les deux nœuds, croît quand la couche du dessous s'assèche, et la moyenne harmonique le fait décroître. La moyenne géométrique (Haverkamp et Vauclin, 1979) suit la référence.
"""
import math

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


@pytest.mark.parametrize("mode", ["max", "harmonic", "geometric"])
def test_water_is_conserved(mode):
    p, before, out = one_wet_day(mode)
    stock = lambda t: sum(t[i] * p[f"z{i + 1}"] for i in range(3)) * 1000.0
    produced = (out[0] + out[1] + out[2]) / p["fsa"]  # la production est rapportée au tronçon, le stock à sa part de sol
    assert torch.allclose(stock(before), stock(out[4]) + produced, atol=0.05), f"écart {float((stock(before) - stock(out[4]) - produced).abs().max()):.3f} mm"


# Sol médian appris sur la plaine de la Montérégie (profil unifié livré le 2026-11-21) : porosité, capacité au champ, point de flétrissement, conductivité à saturation en m/h, par couche.
LAYERS = {"up": (0.560, 0.355, 0.109, 0.221 / 24.0), "down": (0.556, 0.345, 0.143, 0.246 / 24.0)}
VG_N = 1.34
HALF_THICKNESS_M = {"up": 0.15 / 2.0, "down": 0.53 / 2.0}
# Teneurs en eau rapportées à la porosité, couche du dessus puis du dessous : sol ressuyé, puis sous-sol de plus en plus sec, puis profil proche de la saturation.
STATES = [(0.75, 0.64), (0.75, 0.47), (0.66, 0.44), (0.95, 0.65), (0.90, 0.85)]


def node(side: str, fraction: float):
    """Conductivité (m/h) et succion (m) d'un nœud, par les fonctions de la colonne, et sa courbe K(succion) en nombres flottants."""
    porosity, field_capacity, wilting_point, k_sat = (torch.tensor(v, dtype=torch.float64) for v in LAYERS[side])
    n = torch.tensor(VG_N, dtype=torch.float64)
    theta_r, alpha = bv.vg_through(porosity, field_capacity, wilting_point, n)
    theta = fraction * porosity
    m = 1.0 - 1.0 / VG_N

    def k_of_suction(suction: float) -> float:
        se = (1.0 + (float(alpha) * max(suction, 0.0)) ** VG_N) ** (-m)
        return float(k_sat) * math.sqrt(se) * (1.0 - (1.0 - se ** (1.0 / m)) ** m) ** 2

    return float(bv.vg_K(theta, porosity, k_sat, n, theta_r)), float(bv.vg_psi(theta, porosity, n, theta_r, alpha)), k_of_suction


def steady_flux_m_per_h(suction_up: float, suction_down: float, k_up, k_down, steps: int = 2000) -> float:
    """Référence : q = K(succion) (d succion / dz + 1) constant du nœud du dessus au nœud du dessous, chaque demi-couche avec sa courbe, succion continue à l'interface ; q par dichotomie sur la succion d'arrivée."""
    def arrival(q: float) -> float:
        suction = suction_up
        for side, k_of_suction in (("up", k_up), ("down", k_down)):
            dz = HALF_THICKNESS_M[side] / steps
            for _ in range(steps):
                suction = min(max(suction + dz * (q / max(k_of_suction(suction), 1e-300) - 1.0), 0.0), 1e5)
        return suction

    low, high = -14.0, 0.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if arrival(10.0 ** middle) > suction_down else (middle, high)
    return 10.0 ** (0.5 * (low + high))


def rule_over_reference(rule: str) -> list[float]:
    """Flux de la règle d'interface, tel que la colonne l'écrit, rapporté au flux de référence, pour chaque état."""
    ratios = []
    for fraction_up, fraction_down in STATES:
        k_a, suction_a, curve_a = node("up", fraction_up)
        k_b, suction_b, curve_b = node("down", fraction_down)
        gradient = (suction_b - suction_a) / (HALF_THICKNESS_M["up"] + HALF_THICKNESS_M["down"]) + 1.0
        k_interface = float(bv.interlayer_conductivity(torch.tensor(k_a, dtype=torch.float64), torch.tensor(k_b, dtype=torch.float64), rule))
        ratios.append(k_interface * gradient / steady_flux_m_per_h(suction_a, suction_b, curve_a, curve_b))
    return ratios


def test_node_curve_matches_the_column_functions():
    """La courbe K(succion) de la référence est celle de la colonne : K(succion(theta)) redonne K(theta)."""
    for side, fraction in (("up", 0.75), ("down", 0.47)):
        k, suction, curve = node(side, fraction)
        assert curve(suction) == pytest.approx(k, rel=1e-6)


def test_harmonic_mean_starves_a_dry_subsoil():
    """Le constat : sous une couche ressuyée, un sous-sol plus sec reçoit moins d'eau, et le flux tombe sous le quart de la référence."""
    ratios = rule_over_reference("harmonic")
    assert ratios[1] < 0.25 and ratios[2] < 0.25, ratios
    assert ratios[1] < 0.5 * ratios[0], ratios


def test_geometric_mean_follows_the_steady_flux():
    """La moyenne géométrique reste à moins d'un facteur deux de la référence, du sous-sol sec au profil presque saturé."""
    ratios = rule_over_reference("geometric")
    assert all(0.5 < r < 2.0 for r in ratios), ratios


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        bv.interlayer_conductivity(torch.tensor(1.0), torch.tensor(1.0), "arithmetic")
