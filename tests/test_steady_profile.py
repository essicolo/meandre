"""Bancs du profil permanent de Kisch (meandre/vertical/steady_profile.py) : flux nul contre l'hydrostatique, solution analytique de Gardner, succion limite, cas du sable de SEEP/W, gradient."""
import math

import numpy as np
import torch

from meandre.vertical import hydrostatic
from meandre.vertical.steady_profile import steady_profile, van_genuchten_profile

T = lambda v: torch.tensor(v, dtype=torch.float64)

# Trois sols de Cosby (loam sableux, loam, loam argileux), forme CLM ; ks en m/j.
SAND = T([65.0, 40.0, 30.0])
CLAY = T([10.0, 20.0, 35.0])
THETAS = 0.489 - 0.00126 * SAND
PSIS = 10.0 * 10.0 ** (1.88 - 0.0131 * SAND) / 1000.0
B = 2.91 + 0.159 * CLAY
KS = 0.0070556 * 10.0 ** (-0.884 + 0.0153 * SAND) * 86.4
ALPHA = 1.0 / PSIS
N = 1.0 + 1.0 / B
THETA_R = torch.zeros(3, dtype=torch.float64)
HEIGHTS = T([0.0, 0.05, 0.3, 1.0, 2.0, 5.0, 20.0]).expand(3, -1).contiguous()


def _fine_integral(psi_of_y, theta_of_psi, h, count=200001):
    y = np.linspace(0.0, h, count)
    return np.trapezoid(theta_of_psi(psi_of_y(y)), y)


def test_zero_flux_is_hydrostatic():
    water, suction = van_genuchten_profile(HEIGHTS, torch.zeros(3, 1, dtype=torch.float64), THETAS, THETA_R, ALPHA, N, KS)
    assert torch.allclose(suction[:, 0], HEIGHTS, rtol=1e-6, atol=1e-6)
    for i in range(3):
        th = lambda s: hydrostatic._vg_theta(torch.as_tensor(s), THETAS[i], THETA_R[i], ALPHA[i], N[i]).numpy()
        for j, h in enumerate(HEIGHTS[i].tolist()):
            ref = _fine_integral(lambda y: y, th, h)
            assert abs(water[i, 0, j].item() - ref) <= 1e-4 * max(ref, 1e-3), (i, h, water[i, 0, j].item(), ref)


def _gardner(ks, a, ts, tr, b):
    theta_of = lambda s: tr + (ts - tr) * torch.exp(-b * s)
    k_of = lambda s: ks * torch.exp(-a * s)
    return theta_of, k_of


def test_gardner_analytic():
    """Gardner, K = Ks exp(−a ψ) : exp(−a ψ) = r + (1 − r) exp(−a y), r = q / Ks, pour une recharge et une remontée. Écart relatif admis 5e-4 : avec 400 points, il atteint 2,6e-4 sur la succion à 70 % de la hauteur maximale d'une remontée, 1e-4 sur l'eau (mesuré 2026-12-08)."""
    ks, a, ts, tr, b = 0.5, 4.0, 0.4, 0.05, 2.0
    theta_of, k_of = _gardner(ks, a, ts, tr, b)
    heights = T([[0.0, 0.1, 0.5, 1.0, 3.0, 10.0]])
    for q in (0.01, 0.001, -0.002):
        water, suction = steady_profile(heights, T([[q]]), theta_of, k_of)
        r = q / ks
        psi_of_y = lambda y: -np.log(np.clip(r + (1.0 - r) * np.exp(-a * np.asarray(y)), 1e-300, None)) / a
        th = lambda s: tr + (ts - tr) * np.exp(-b * s)
        y_max = math.inf if r >= 0 else math.log((1.0 - r) / -r) / a
        for j, h in enumerate(heights[0].tolist()):
            if h >= 0.98 * y_max:
                continue
            assert abs(suction[0, 0, j].item() - psi_of_y(h)) <= 5e-4 * max(psi_of_y(h), 1e-2), (q, h, suction[0, 0, j].item(), psi_of_y(h))
            ref = _fine_integral(psi_of_y, th, h)
            assert abs(water[0, 0, j].item() - ref) <= 5e-4 * max(ref, 1e-3), (q, h, water[0, 0, j].item(), ref)


def test_recharge_tends_to_limiting_suction():
    """Sous recharge, la succion se stabilise à ψ* où K(ψ*) = q, et la porosité de drainage tombe à θ_s − θ(ψ*)."""
    flux = T([[0.001, 0.003]]).expand(3, -1)
    heights = T([30.0, 30.5]).expand(3, -1).contiguous()
    water, suction = van_genuchten_profile(heights, flux, THETAS, THETA_R, ALPHA, N, KS)
    k = hydrostatic._vg_k(suction[..., 0], KS[:, None], ALPHA[:, None], N[:, None])
    assert torch.allclose(k, flux, rtol=1e-3)
    theta_star = hydrostatic._vg_theta(suction[..., 0], THETAS[:, None], THETA_R[:, None], ALPHA[:, None], N[:, None])
    assert torch.allclose((water[..., 1] - water[..., 0]) / 0.5, theta_star, rtol=1e-4)


def test_capillary_rise_has_finite_height():
    """Sous remontée, la succion dépasse la hauteur, de plus en plus vite."""
    water, suction = van_genuchten_profile(HEIGHTS, torch.full((3, 1), -0.001, dtype=torch.float64), THETAS, THETA_R, ALPHA, N, KS)
    _, hydro = van_genuchten_profile(HEIGHTS, torch.zeros(3, 1, dtype=torch.float64), THETAS, THETA_R, ALPHA, N, KS)
    assert bool((suction[:, 0, 1:] > hydro[:, 0, 1:]).all())
    assert bool((suction[:, 0, -1] > 100.0 * HEIGHTS[:, -1]).all())


def test_seepw_sand():
    """Sable du cas de vérification SEEP/W (Ks 1,1e-5 m/s) sous le flux qui y traverse l'argile (1,3e-7 m/s) : au-dessus de la frange, la succion se stabilise à 5,22 kPa, 0,532 m. La conductivité du sable est une loi de Gardner passant par ces deux points, la courbe publiée n'étant donnée qu'en figure : le banc vérifie la forme du profil, pas la courbe."""
    day = 86400.0
    ks, q, psi_star = 1.1e-5 * day, 1.3e-7 * day, 5.22 / 9.81
    a = math.log(ks / q) / psi_star
    theta_of, k_of = _gardner(ks, a, 0.35, 0.05, 3.0)
    heights = T([[0.1, 0.5, 1.0, 1.5, 2.0]])
    _, suction = steady_profile(heights, T([[q]]), theta_of, k_of)
    assert abs(suction[0, 0, 0].item() - 0.1) < 0.002  # frange hydrostatique près de la nappe
    assert abs(suction[0, 0, -1].item() - psi_star) < 0.005 * psi_star  # partie verticale du profil
    assert abs(suction[0, 0, -1].item() - suction[0, 0, -2].item()) < 1e-3


def test_gradient_matches_finite_difference():
    alpha = ALPHA.clone().requires_grad_(True)
    ks = KS.clone().requires_grad_(True)
    flux = T([[0.002, -0.0005]]).expand(3, -1).clone().requires_grad_(True)
    heights = T([0.5, 2.0, 8.0]).expand(3, -1).contiguous()
    f = lambda al, k, q: van_genuchten_profile(heights, q, THETAS, THETA_R, al, N, k)[0].sum()
    f(alpha, ks, flux).backward()
    for name, base, grad in (("alpha", ALPHA, alpha.grad), ("ks", KS, ks.grad)):
        for i in range(3):
            eps = 1e-5 * base[i].item()
            up, dn = base.clone(), base.clone()
            up[i] += eps
            dn[i] -= eps
            args = lambda v: (v, KS, flux.detach()) if name == "alpha" else (ALPHA, v, flux.detach())
            fd = (f(*args(up)) - f(*args(dn))).item() / (2.0 * eps)
            assert abs(grad[i].item() - fd) <= 1e-3 * abs(fd) + 1e-9, (name, i, grad[i].item(), fd)
    up, dn = flux.detach().clone(), flux.detach().clone()
    up[0, 0] += 1e-7
    dn[0, 0] -= 1e-7
    fd = (f(ALPHA, KS, up) - f(ALPHA, KS, dn)).item() / 2e-7
    assert abs(flux.grad[0, 0].item() - fd) <= 1e-3 * abs(fd), (flux.grad[0, 0].item(), fd)


def test_flux_above_saturated_conductivity_keeps_profile_saturated():
    """Recharge supérieure à la conductivité à saturation (silt uniforme de la banque de matériaux, Ksat 1e-8 m/s, soit 0,86 mm/j, sous 1 mm/j) : profil saturé, sans valeur non définie."""
    heights = T([[0.5, 2.0]])
    water, suction = van_genuchten_profile(heights, T([[0.001, 0.0005]]), T([0.4895]), T([0.0538]), T([0.0694]), T([4.8133]), T([1e-8 * 86400.0]))
    assert torch.isfinite(water).all() and torch.isfinite(suction).all()
    assert torch.allclose(water[0, 0], 0.4895 * heights[0]) and (suction[0, 0] == 0).all()
    assert (water[0, 1] < 0.4895 * heights[0]).all() and (suction[0, 1] > 0).all()
