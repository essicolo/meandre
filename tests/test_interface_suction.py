"""Banc de la succion d'interface prise au sommet de la couche 3 (`column.interface_suction = "hydrostatic_top"`), écrit le 2026-11-28.

Motif : l'échange de Darcy entre les couches 2 et 3 prend la succion de la teneur en eau moyenne de la couche 3, placée en son milieu, à (z2 + z3) / 2 du milieu de la couche 2. Avec le profil jusqu'au roc, la couche 3 fait plusieurs mètres : l'eau de sa zone saturée ne remonte presque pas vers les racines, et le profil simule l'été 1,8 à 2,4 fois le débit observé au Saint-Laurent sud-ouest (R687). Sous l'équilibre hydrostatique de la couche 3, la succion de son sommet vaut z3 − w, w la hauteur de la nappe au-dessus de sa base, tirée de la même table que la transmissivité ; l'échange se calcule entre le milieu de la couche 2 et ce sommet, à z2 / 2.
"""
import torch

from meandre.hydrotel.bv3c2 import exchange_flux, vg_K_of_suction, vg_psi, vg_through
from meandre.utils import settings
from meandre.vertical.hydrostatic import table, top_suction

D = torch.float64


def _layer3(z3=6.0):
    f = lambda x: torch.tensor([x], dtype=D)
    thetas, fc, wp, n, ks = f(0.42), f(0.25), f(0.10), f(1.6), f(0.02)
    theta_r, alpha = vg_through(thetas, fc, wp, n)
    return dict(z=f(z3), thetas=thetas, theta_r=theta_r, alpha=alpha, n=n, ks=ks)


def test_default_is_the_layer_mean():
    assert settings.get("column.interface_suction") == "layer_mean"


def test_top_suction_is_the_distance_to_the_water_table():
    lay = _layer3()
    theta_bar, _, h = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
    # Points de la grille au-dessus de la base : nappe a la hauteur h, succion du sommet z − h.
    for j in range(-16, 0):
        s = top_suction(theta_bar[:, j], theta_bar, lay["z"])
        torch.testing.assert_close(s, lay["z"] - h[:, j], rtol=1e-6, atol=1e-6)
    # Couche saturee : succion nulle au sommet.
    torch.testing.assert_close(top_suction(lay["thetas"], theta_bar, lay["z"]), torch.zeros(1, dtype=D), atol=1e-6, rtol=0)


def test_no_exchange_when_both_layers_sit_on_the_same_water_table():
    lay = _layer3()
    theta_bar, _, h = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
    z2 = torch.tensor([0.8], dtype=D)
    theta3 = theta_bar[:, -4]
    s_top = top_suction(theta3, theta_bar, lay["z"])
    psi2 = s_top + z2 / 2.0   # couche 2 en equilibre avec la meme nappe
    k = torch.tensor([0.01], dtype=D)
    top = exchange_flux(k, psi2, s_top, z2 / 2.0)
    assert abs(float(top)) < 1e-9
    # Avec la succion moyenne au milieu de la couche 3, le meme etat d'equilibre echange de l'eau.
    mean = exchange_flux(k, psi2, vg_psi(theta3, lay["thetas"], lay["n"], lay["theta_r"], lay["alpha"]), (z2 + lay["z"]) / 2.0)
    assert abs(float(mean)) > 0.1 * float(k)


def test_dry_layer_two_draws_water_from_a_thick_layer_three():
    lay = _layer3()
    theta_bar, _, h = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
    z2 = torch.tensor([0.8], dtype=D)
    theta3 = theta_bar[:, -4]   # nappe pres du sommet de la couche 3
    psi2 = torch.tensor([5.0], dtype=D)   # couche 2 seche, 5 m de succion
    s_top = top_suction(theta3, theta_bar, lay["z"])
    k_top = vg_K_of_suction(s_top, lay["ks"], lay["n"], lay["alpha"])
    up_top = -exchange_flux(k_top, psi2, s_top, z2 / 2.0)
    psi3 = vg_psi(theta3, lay["thetas"], lay["n"], lay["theta_r"], lay["alpha"])
    up_mean = -exchange_flux(k_top, psi2, psi3, (z2 + lay["z"]) / 2.0)
    assert float(up_top) > 0.0
    assert float(up_top) > 5.0 * max(float(up_mean), 0.0)


def test_top_suction_has_a_finite_gradient():
    lay = _layer3()
    theta_bar, _, _ = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
    theta = torch.linspace(float(theta_bar[0, 0]) + 1e-4, 0.4199, 50, dtype=D, requires_grad=True)
    s = top_suction(theta, theta_bar.expand(50, -1), lay["z"].expand(50))
    g, = torch.autograd.grad(s.sum(), theta)
    assert torch.isfinite(g).all() and torch.all(g <= 0.0)
