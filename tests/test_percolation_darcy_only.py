"""Banc de la percolation de la couche 3 par Darcy seul (2026-11-26).

Motif (inventaire du 2026-11-26, SOL-7 et NAP-2) : la percolation de la couche 3 vers la nappe portait trois rabotages, un plafond min(q, plafond) de 0,25 à 4 mm/j tiré de la classe de drainage, une rampe de 0,5 m sur la profondeur de nappe et un facteur 0,5 dès que le sol gèle. La rampe est remplacée par le gradient de Darcy vers la nappe (`groundwater.deep_drainage_gradient = darcy`, banc tests/test_deep_drainage_darcy.py). Ce banc juge les deux autres réglages :
- `groundwater.percolation_ceiling = none` : le plafond déclaré du processus de percolation est ignoré ; le flux est la moyenne harmonique de K(θ3) et de la conductivité du roc sous le gradient de Darcy, donc borné par le roc en série ;
- `column.deep_drainage_frost = layer_share` : le facteur 0,5 disparaît, la percolation est freinée par la part gelée de la couche 3 seule, sans saut au passage du gel.
Défauts (`declared`, `half`) : le clone d'origine, au bit près.
"""
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.hydrotel.bv3c2 import vg_K, vg_psi, vg_through
from meandre.utils import settings
from meandre.vertical import soil_processes as sp

D = torch.float64
# Conductivité du roc de l'ordre des médianes PACES (1e-6 m/s = 3,6e-3 m/h) ; plafond de la classe de drainage 2 mm/j.
K_ROCK = 3.6e-3
CEILING = 2.0 / 24000.0


def _params(n, distance=None, ceiling=CEILING):
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).expand(n).clone()
    f = lambda x: torch.full((n,), float(x), dtype=D)
    for i in (1, 2, 3):
        thr, a = vg_through(p[f"thetas{i}"], f(0.30), f(0.12), f(1.5))
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = f(1.5), thr, a
    p["thetacc3"], p["thetapf3"] = f(0.30), f(0.12)
    # Couche 3 épaisse (3 m, l'ordre appris sur la Montérégie) : sa teneur en eau varie peu en un jour, le flux journalier se compare à celui de la teneur initiale.
    p["z3"] = f(3.0)
    p["soil_profile"] = sp.SoilProfile(processes=(sp.SoilProcess(layer=3, kind="percolation", form="PERC_INTERFACE", params={"k_below": K_ROCK}, ceiling=ceiling),))
    if distance is not None:
        p["water_table_distance_m"] = distance
    return p


def _day(theta3, distance=None, frost_cm=0.0, swe=0.0, ceiling=CEILING, with_theta=False):
    n = theta3.shape[0]
    f = lambda x: torch.full((n,), float(x), dtype=D)
    m = bv.BV3C2Clone(n_substep=64, frozen_gate_continuous=True)
    m.semi_implicite = True
    out = m(f(0.30), f(0.30), theta3, f(0.0), f(0.0), f(frost_cm), f(swe), _params(n, distance, ceiling))
    return (out[2], out[4][2]) if with_theta else out[2]


def test_defaults_are_the_clone():
    assert settings.get("groundwater.percolation_ceiling") == "declared"
    assert settings.get("column.deep_drainage_frost") == "half"


def test_default_keeps_the_ceiling_bit_for_bit(monkeypatch):
    theta3 = torch.tensor([0.42, 0.36], dtype=D)
    # Au défaut, le flux est plafonné : 2 mm/j au plus sur la fraction perméable.
    q = _day(theta3)
    assert torch.all(q <= 2.0 * 0.90 + 1e-9)
    monkeypatch.setenv("MEANDRE_PERCOLATION_PLAFOND", "declared")
    assert torch.equal(_day(theta3), q)


def test_without_ceiling_flux_is_harmonic_mean_under_darcy_gradient(monkeypatch):
    monkeypatch.setenv("MEANDRE_DRAINAGE_PROFOND_GRADIENT", "darcy")
    monkeypatch.setenv("MEANDRE_PERCOLATION_PLAFOND", "none")
    theta3 = torch.tensor([0.42, 0.36], dtype=D)
    distance = torch.tensor([4.0, 6.0], dtype=D)
    q, theta3_end = _day(theta3, distance, with_theta=True)
    # Sans plafond, identique au bit à un processus qui n'en déclare pas.
    assert torch.equal(q, _day(theta3, distance, ceiling=None))
    # Référence : Darcy, K d'interface = moyenne harmonique de K(θ3) et du roc, gradient (d − s₃)/d. La couche 3 sèche pendant le jour : le flux journalier se tient entre ceux des teneurs de fin et de début de journée.
    p = _params(2)

    def darcy_mm_per_day(theta):
        k3 = vg_K(theta, p["thetas3"], p["ks3"], p["vg_n3"], p["theta_r3"])
        k_interface = 2.0 * k3 * K_ROCK / (k3 + K_ROCK)
        s3 = vg_psi(theta, p["thetas3"], p["vg_n3"], p["theta_r3"], p["vg_alpha3"])
        gradient = torch.clamp((distance - s3) / distance, 0.0, 1.0)
        return k_interface * gradient * 24.0 * 1000.0 * 0.90

    low = torch.minimum(darcy_mm_per_day(theta3), darcy_mm_per_day(theta3_end))
    high = torch.maximum(darcy_mm_per_day(theta3), darcy_mm_per_day(theta3_end))
    assert torch.all(q >= low * (1.0 - 1e-6)) and torch.all(q <= high * (1.0 + 1e-6))
    # Le plafond de 2 mm/j aurait raboté ces flux.
    assert torch.all(q > 2.0 * 0.90)
    # Borné par le roc en série : jamais plus que 2 K_roc sous gradient unitaire.
    assert torch.all(q <= 2.0 * K_ROCK * 24.0 * 1000.0 * 0.90)


def test_frost_onset_is_continuous_without_the_half_factor(monkeypatch):
    monkeypatch.setenv("MEANDRE_PERCOLATION_PLAFOND", "none")
    theta3 = torch.tensor([0.42], dtype=D)
    thawed = _day(theta3, frost_cm=0.0)
    # Clone : le drainage profond est divisé par deux dès le premier millimètre de gel.
    assert torch.allclose(_day(theta3, frost_cm=0.1), 0.5 * thawed, rtol=0.05)
    monkeypatch.setenv("MEANDRE_DRAINAGE_PROFOND_GEL", "layer_share")
    assert torch.allclose(_day(theta3, frost_cm=0.1), thawed, rtol=1e-3)
    # Frein de la couche 3 seule : aucun effet tant que le gel n'atteint pas son sommet (z1 + z2), puis une baisse continue avec la profondeur.
    p = _params(1)
    top3_cm = float((p["z1"] + p["z2"])[0]) * 100.0
    below = _day(theta3, frost_cm=top3_cm - 0.01)
    above = _day(theta3, frost_cm=top3_cm + 0.01)
    assert torch.allclose(below, above, rtol=1e-3)
    deep = _day(theta3, frost_cm=top3_cm + 150.0)
    assert float(deep[0]) < 0.6 * float(thawed[0])
