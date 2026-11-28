"""Banc de la conductivité décroissante avec la profondeur dans la couche 3 (`column.conductivity_decay`), écrit le 2026-11-28.

Motif : avec le profil jusqu'au roc (R686, R687), la couche 3 fait 9 m en médiane et sa conductivité est uniforme ; la transmissivité de Dupuit croît comme l'épaisseur saturée, le débit d'été simulé vaut 2,7 fois l'observé en juillet au Saint-Laurent sud-ouest à poids initiaux et l'entraînement colle le facteur de profondeur du roc à sa borne basse. Posé, la conductivité de la couche 3 décroît en exp(−d / e) sous son sommet, d la profondeur sous le sommet de la couche et e une longueur apprise par tronçon (forme de Fan et al. 2013, K = K0 exp(−z'/f) sous le sol). Absent, rien ne change.
"""
import math

import torch

from meandre.utils import settings
from meandre.vertical.hydrostatic import table


def _soil(n=3):
    z = torch.tensor([9.0, 4.0, 1.2])[:n]
    return z, torch.full((n,), 0.45), torch.full((n,), 0.05), torch.full((n,), 1.5), torch.full((n,), 1.6), torch.full((n,), 0.02)


def test_default_is_off():
    assert settings.get("column.conductivity_decay") is False


def test_without_decay_the_table_is_unchanged():
    args = _soil()
    a = table(*args)
    b = table(*args, decay_length=None)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)


def test_saturated_layer_matches_the_exponential_integral():
    z, ths, thr, alpha, n, ks = _soil()
    e = torch.tensor([1.0, 2.0, 0.5])
    _, t, h = table(z, ths, thr, alpha, n, ks, decay_length=e)
    # Dernier point de la grille : nappe au sommet, couche saturee.
    torch.testing.assert_close(h[:, -1], z)
    expected = ks * e * (1.0 - torch.exp(-z / e))
    torch.testing.assert_close(t[:, -1], expected, rtol=1e-5, atol=1e-9)


def test_long_decay_tends_to_the_uniform_layer():
    args = _soil()
    _, t0, _ = table(*args)
    _, t1, _ = table(*args, decay_length=torch.full((3,), 1e5))
    torch.testing.assert_close(t1, t0, rtol=1e-3, atol=1e-9)


def test_transmissivity_is_bounded_by_the_decay_length():
    z, ths, thr, alpha, n, ks = _soil()
    e = torch.full((3,), 1.0)
    _, t, _ = table(z, ths, thr, alpha, n, ks, decay_length=e)
    assert torch.all(t <= ks[:, None] * e[:, None] * (1.0 + 1e-5))


def test_gradient_reaches_the_decay_length():
    z, ths, thr, alpha, n, ks = _soil()
    e = torch.tensor([1.0, 2.0, 0.5], requires_grad=True)
    _, t, _ = table(z, ths, thr, alpha, n, ks, decay_length=e)
    t.sum().backward()
    assert torch.isfinite(e.grad).all() and torch.all(e.grad > 0)


def test_decay_length_output_is_declared():
    from meandre.spatial.field_network import FIELD_BOUNDS, SpatialParams, _log_center
    assert "conductivity_decay_length" in SpatialParams.__dataclass_fields__
    assert FIELD_BOUNDS["conductivity_decay_length"] == (0.1, 100.0, "log10")
    assert math.isclose(_log_center("conductivity_decay_length"), 1.0)
