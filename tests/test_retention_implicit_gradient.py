"""Banc du gradient de la courbe de rétention par rapport au point de flétrissement (`column.retention_implicit_gradient`), écrit le 2026-11-26.

Motif : `vg_through` trouve la teneur résiduelle θr par dichotomie sous `torch.no_grad`, si bien que le point de flétrissement n'a aucun gradient et que le champ spatial ne l'apprend jamais (θwp des couches 2 et 3 lus sans gradient, inventaire du 2026-11-25). Le théorème des fonctions implicites donne la dérivée exacte : un pas de Newton hors de `no_grad` autour de la racine, de valeur inchangée.
"""
import torch

from meandre.hydrotel.bv3c2 import PSI_FC_M, PSI_WP_M, vg_through
from meandre.utils import settings

D = torch.float64
ENV = "MEANDRE_RETENTION_GRADIENT_IMPLICITE"


def _inputs():
    f = lambda x: torch.tensor([x], dtype=D, requires_grad=True)
    return f(0.371), f(0.179), f(0.0765), f(2.01)


def _vg_theta(psi, ths, thr, alpha, n):
    m = 1.0 - 1.0 / n
    return thr + (ths - thr) * (1.0 + (alpha * psi) ** n) ** (-m)


def test_default_is_off():
    assert settings.get("column.retention_implicit_gradient") is False


def test_value_unchanged_and_wilting_point_has_the_exact_gradient(monkeypatch):
    ths, fc, wp, n = _inputs()
    ref_thr, ref_alpha = vg_through(ths, fc, wp, n)
    monkeypatch.setenv(ENV, "1")
    thr, alpha = vg_through(ths, fc, wp, n)
    assert abs(float(thr - ref_thr)) < 1e-10 and abs(float(alpha - ref_alpha)) < 1e-10
    # La courbe passe par les deux points.
    assert abs(float(_vg_theta(PSI_FC_M, ths, thr, alpha, n) - fc)) < 1e-8
    assert abs(float(_vg_theta(PSI_WP_M, ths, thr, alpha, n) - wp)) < 1e-8
    g_thr, = torch.autograd.grad(thr.sum(), wp, retain_graph=True)
    # Différence finie centrée sur le point de flétrissement.
    h = 1e-6
    with torch.no_grad():
        up = vg_through(ths, fc, wp + h, n)[0]
        down = vg_through(ths, fc, wp - h, n)[0]
    fd = float(up - down) / (2 * h)
    assert float(g_thr) != 0.0
    assert abs(float(g_thr) - fd) <= 1e-3 * abs(fd)
