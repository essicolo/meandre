"""Conductivité d'interface géométrique des tranches : gradient fini en simple précision quand une tranche sèche a une conductivité nulle.

Le 3 décembre 2026, trois blocs d'entraînement sur trois étaient rejetés pour gradient non fini : la racine du produit des conductivités a une dérivée infinie en zéro, et le plancher de 1e-60 vaut zéro en simple précision.
"""
import torch

from meandre.vertical.deep_slices import _interface


def test_geometric_interface_has_finite_gradient_on_a_dry_slice():
    ka = torch.tensor([1e-2, 0.0, 0.0, 1e-25, 3e-3], dtype=torch.float32, requires_grad=True)
    kb = torch.tensor([0.0, 1e-2, 0.0, 1e-25, 2e-4], dtype=torch.float32, requires_grad=True)
    k, wa, wb = _interface(ka, kb, "geometric")
    k.sum().backward()
    for g in (k, wa, wb, ka.grad, kb.grad):
        assert bool(torch.isfinite(g).all()), g
    assert float(k.detach()[0]) == 0.0 and float(k.detach()[2]) == 0.0


def test_geometric_interface_is_the_geometric_mean_when_wet():
    ka, kb = torch.tensor([3e-3, 5e-2]), torch.tensor([2e-4, 1e-6])
    k, wa, wb = _interface(ka, kb, "geometric")
    assert torch.allclose(k, torch.sqrt(ka * kb), rtol=1e-6)
    assert torch.allclose(wa, 0.5 * k / ka, rtol=1e-6) and torch.allclose(wb, 0.5 * k / kb, rtol=1e-6)
