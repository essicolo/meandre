"""La dérivée locale du sol à tranches, en mode direct, égale celle de la rétropropagation, sur les deux lois et au-delà de la saturation."""
import torch
import pytest

from meandre.hydrotel.bv3c2 import vg_K, vg_psi
from meandre.vertical.deep_slices import SliceLaw, _value_and_slope


def _reverse(fn, x):
    xd = x.detach().requires_grad_(True)
    y = fn(xd)
    g, = torch.autograd.grad(y.sum(), xd, allow_unused=True)
    return y.detach(), (torch.zeros_like(xd) if g is None else g)


@pytest.mark.parametrize("kind", ["van_genuchten_ippisch", "gardner_kirchhoff"])
def test_forward_mode_slope_equals_reverse(kind):
    torch.manual_seed(0)
    m, n = 40, 6
    thetas = torch.full((m,), 0.45)
    theta_r = torch.full((m,), 0.05)
    alpha = torch.rand(m) * 3.0 + 0.5
    vg_n = torch.rand(m) * 1.5 + 1.2
    ks = (torch.rand(m) * 0.05 + 1e-4).requires_grad_(True)
    law = SliceLaw(kind, thetas, theta_r, alpha, vg_n, ks, 0.0, 1e-4)
    x = torch.rand(m, n) * 0.45 + 0.03
    x[:, 0] = 0.46
    x[:, 1] = 0.45
    for fn in (law.k, law.psi):
        v0, g0 = _reverse(fn, x)
        v1, g1 = _value_and_slope(fn, x)
        assert torch.equal(v0, v1)
        assert torch.allclose(g0, g1, rtol=1e-6, atol=0)
        assert not v1.requires_grad and not g1.requires_grad


def test_forward_mode_slope_layer_one_laws():
    torch.manual_seed(1)
    m = 30
    ths, thr = torch.full((m,), 0.5), torch.full((m,), 0.06)
    ks = torch.rand(m) * 0.1 + 1e-3
    vn = torch.rand(m) * 1.0 + 1.3
    va = torch.rand(m) * 2.0 + 0.5
    x = torch.rand(m) * 0.5 + 0.02
    for fn in (lambda t: vg_K(t, ths, ks, vn, thr), lambda t: vg_psi(t, ths, vn, thr, va)):
        v0, g0 = _reverse(fn, x)
        v1, g1 = _value_and_slope(fn, x)
        assert torch.equal(v0, v1)
        assert torch.allclose(g0, g1, rtol=1e-6, atol=0)


def test_compile_slices_is_declared_and_off_by_default():
    """column.compile_slices est déclaré et désactivé par défaut : sans lui, le sol à tranches s'exécute opération par opération."""
    from meandre.utils import settings
    assert settings.SCHEMA["column.compile_slices"].default is False
