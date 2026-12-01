"""Banc du bilan des prélèvements souterrains du profil jusqu'au roc (`column.withdrawal_on_reach_area`), écrit le 2026-12-01 (audit physique, registre R699).

La hauteur prélevée est calculée sur l'aire locale du tronçon (model.py : m³/s × 86,4 / km²) ; la teneur de la couche 3 est par unité de surface de sol. Retirée telle quelle de la couche 3, elle ne faisait perdre au tronçon que le prélèvement multiplié par la fraction de sol fsa : un tronçon à 30 % d'eau libre et d'imperméable perdait 30 % de moins que le prélèvement imposé.
"""
import pytest
import torch

from meandre.utils import settings
from meandre.vertical.hydrotel_column import withdraw_from_layer3

D = torch.float64


def case():
    """Trois tronçons : sol seul, 30 % d'eau libre et d'imperméable, 90 % ; couche 3 de 8 m, theta 0,30, theta_r 0,07 ; prélèvement de 2 mm/j du tronçon."""
    fsa = torch.tensor([1.0, 0.7, 0.1], dtype=D)
    theta3 = torch.full((3,), 0.30, dtype=D)
    return theta3, torch.full((3,), 0.07, dtype=D), torch.full((3,), 8.0, dtype=D), fsa, torch.full((3,), -2.0, dtype=D)


def reach_loss_mm(theta3, theta3_new, z3, fsa):
    """Eau perdue par le tronçon (mm du tronçon) : variation de la teneur de la couche 3 fois son épaisseur et la fraction de sol."""
    return (theta3 - theta3_new) * z3 * 1000.0 * fsa


def test_default_keeps_the_former_model():
    assert settings.get("column.withdrawal_on_reach_area") is False
    theta3, thr, z3, fsa, w = case()
    new, taken = withdraw_from_layer3(theta3, thr, z3, fsa, w, False)
    assert torch.allclose(reach_loss_mm(theta3, new, z3, fsa), 2.0 * fsa)


def test_reach_loses_exactly_the_imposed_withdrawal():
    theta3, thr, z3, fsa, w = case()
    new, taken = withdraw_from_layer3(theta3, thr, z3, fsa, w, True)
    assert torch.allclose(reach_loss_mm(theta3, new, z3, fsa), torch.full((3,), 2.0, dtype=D), rtol=0.0, atol=1e-9)
    assert torch.allclose(taken, w)


def test_withdrawal_is_bounded_by_the_water_of_the_reach():
    """Un prélèvement plus grand que l'eau de la couche 3 au-dessus de theta_r, rapportée au tronçon, n'en prend que cette eau ; un rejet entre en entier."""
    theta3, thr, z3, fsa, _ = case()
    available = (theta3 - thr) * z3 * 1000.0 * fsa
    new, taken = withdraw_from_layer3(theta3, thr, z3, fsa, -2.0 * available, True)
    assert torch.allclose(new, thr)
    assert torch.allclose(-taken, available)
    new, taken = withdraw_from_layer3(theta3, thr, z3, fsa, torch.full((3,), 5.0, dtype=D), True)
    assert torch.allclose(reach_loss_mm(theta3, new, z3, fsa), torch.full((3,), -5.0, dtype=D))
