"""Banc du frein de gel par couche (`column.frozen_throttle`), écrit le 2026-11-24.

Le clone freine tous les flux du sol par la part gelée de la couche 1 : un front de gel à 30 cm, qui dépasse les 15 cm de la couche 1, coupe aussi l'écoulement latéral de la couche 2, gelée à 22 % seulement, et celui de la couche 3, qui ne l'est pas. Mesuré sur la province le 2026-11-24 (R651) : porte active tout l'hiver, l'étiage d'hiver tombe à 0,19 de l'observé. En mode `per_layer`, chaque flux est freiné par la part gelée de la couche qui le porte : part gelée de la couche i = (profondeur du gel − sommet de la couche) / épaisseur, bornée entre 0 et 1.

Épaisseurs du banc : médianes de la province (0,15, 0,68 et 0,99 m).
"""
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.utils import settings

N = 4
Z = (0.15, 0.68, 0.99)
KEY = "column.frozen_throttle"


def one_dry_day(mode: str, frost_cm: float):
    """Un jour sans pluie ni évaporation ni neige, sol à 80 % de la saturation, front de gel donné."""
    settings.override(KEY, mode, force=True)
    try:
        p = bv.make_params("loam", "loam", "loam")
        for i, z in enumerate(Z):
            p[f"z{i + 1}"] = torch.tensor(z)
        for key in list(p):
            if torch.is_tensor(p[key]) and p[key].ndim == 0:
                p[key] = p[key].expand(N).clone()
        soil = bv.BV3C2Clone(n_substep=1200, frozen_gate_continuous=True)
        before = [0.8 * p["thetas1"], 0.8 * p["thetas2"], 0.8 * p["thetas3"]]
        out = soil(before[0], before[1], before[2], torch.zeros(N), torch.zeros(N), torch.full((N,), frost_cm), torch.zeros(N), p)
        return p, before, out
    finally:
        settings.override(KEY, "layer1", force=True)


def lateral_2_mm(out) -> float:
    return float(out[1].mean())


def base_3_mm(out) -> float:
    return float(out[2].mean())


def test_clone_cuts_the_unfrozen_layers():
    """Le constat : gel à 30 cm, le clone annule l'écoulement latéral de la couche 2, gelée à 22 %."""
    assert settings.get(KEY) == "layer1"
    _, _, frozen = one_dry_day("layer1", 30.0)
    _, _, free = one_dry_day("layer1", 0.0)
    assert lateral_2_mm(free) > 0.0
    assert lateral_2_mm(frozen) == 0.0


def test_each_layer_is_braked_by_its_own_frozen_share():
    p, before, out = one_dry_day("per_layer", 30.0)
    _, _, free = one_dry_day("per_layer", 0.0)
    frozen_share_2 = (0.30 - Z[0]) / Z[1]
    # Couche 1 entièrement gelée : son eau ne bouge pas.
    assert torch.allclose(out[4][0], before[0], atol=1e-6)
    # Couche 2 : l'écoulement latéral garde la part non gelée, à l'évolution de l'état près sur un jour.
    assert lateral_2_mm(out) == pytest.approx((1.0 - frozen_share_2) * lateral_2_mm(free), rel=0.10)
    # Couche 3 non gelée : son drainage n'est plus divisé par deux.
    assert base_3_mm(out) == pytest.approx(base_3_mm(free), rel=0.05)


def test_modes_agree_without_frost():
    _, _, a = one_dry_day("layer1", 0.0)
    _, _, b = one_dry_day("per_layer", 0.0)
    for i in range(3):
        assert torch.equal(a[i], b[i])


def test_shallow_frost_only_brakes_layer_1():
    """Gel à 10 cm : la couche 1 est gelée aux deux tiers, les couches 2 et 3 sont libres."""
    _, _, out = one_dry_day("per_layer", 10.0)
    _, _, free = one_dry_day("per_layer", 0.0)
    # La couche 2 reçoit un peu moins d'eau de la couche 1 freinée : son écoulement baisse de quelques pour cent, sans frein propre.
    assert 0.90 * lateral_2_mm(free) < lateral_2_mm(out) <= lateral_2_mm(free)
    assert base_3_mm(out) == pytest.approx(base_3_mm(free), rel=0.05)


@pytest.mark.parametrize("mode", ["layer1", "per_layer"])
def test_water_is_conserved(mode):
    p, before, out = one_dry_day(mode, 30.0)
    stock = lambda t: sum(t[i] * p[f"z{i + 1}"] for i in range(3)) * 1000.0
    stored = p["fsa"] * (stock(out[4]) - stock(before))
    produced = out[0] + out[1] + out[2]
    assert torch.allclose(stored + produced, torch.zeros(N), atol=0.05), f"écart {float((stored + produced).abs().max()):.3f} mm"
