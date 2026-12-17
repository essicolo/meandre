"""Profil de succion permanent au-dessus d'une nappe sous un flux vertical constant (Kisch 1959, plan du 2026-12-07).

Sous un flux q (m/j, positif vers le bas, négatif pour une remontée capillaire), la loi de Darcy dans un sol non saturé homogène s'écrit, en succion ψ (m, positive) à la hauteur y au-dessus de la nappe :

    q = K(ψ) (1 − dψ/dy), soit dy/dψ = K(ψ) / (K(ψ) − q).

C'est l'équation (4) de Kisch (1959), dz = (q/K − 1)⁻¹ dp, réécrite en succion et en hauteur. À flux nul, ψ = y : l'équilibre hydrostatique. Sous une recharge q > 0, la succion croît moins vite que la hauteur et tend vers ψ*, où K(ψ*) = q : au-dessus, le gradient est unitaire et la teneur en eau vaut θ(ψ*). Sous un flux égal ou supérieur à la conductivité à saturation, le profil reste saturé. Sous une remontée q < 0, la succion croît plus vite que la hauteur et devient infinie à la hauteur finie y_max = ∫ K / (K + |q|) dψ : une nappe plus profonde ne peut pas fournir ce flux.

Pour des hauteurs h au-dessus de la nappe, la fonction rend la succion ψ(h) et l'eau entre la nappe et h, ∫₀ʰ θ(ψ(y)) dy (m). La porosité de drainage sous flux, θ_s − ∂W/∂h, s'en déduit : elle tombe de θ_s − θ_r à flux nul vers θ_s − θ(ψ*) sous recharge.

Intégration : y et W sont cumulés par trapèzes sur une variable x à pas constant. À q ≤ 0, ψ = c (eˣ − 1), linéaire près de la nappe et géométrique au-delà, jusqu'à ψ_max. À q > 0, ψ = ψ* (1 − e^{−t}) avec t = (c / ψ*) (eˣ − 1) : la divergence logarithmique de y près de ψ* devient une croissance régulière en t (dy/dt tend vers K / |dK/dψ|). Les deux formes coïncident quand ψ* tend vers l'infini. Au-delà du dernier point de la grille, ψ est constante et l'eau croît de θ(ψ) par mètre. Calcul en float64, la différence K − q près de ψ* perdant sa précision en float32. ψ* se trouve par dichotomie sur log ψ, sans gradient, puis un pas de Newton porte le gradient par rapport à q et aux paramètres de K (fonction implicite).
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from meandre.vertical import hydrostatic

# Résolution numérique de la grille, pas des paramètres physiques.
PROFILE_POINTS = 400  # points de la grille de succion
SUCTION_STEP_M = 1e-4  # c : pas de succion près de la nappe
SUCTION_MAX_M = 1e4  # ψ_max à q ≤ 0, au-delà de tout flétrissement (100 MPa)
T_MAX = 30.0  # à q > 0, le dernier point est à ψ* (1 − e^{−30}) de ψ*
BISECTION_STEPS = 80
LOG_SUCTION_BOUNDS = (-8.0, 8.0)  # log10 de ψ (m) pour la dichotomie de ψ*


def limiting_suction(flux: Tensor, k_of) -> Tensor:
    """ψ* telle que K(ψ*) = q, pour q > 0, de même forme que `flux` ; K décroissante. Gradient par un pas de Newton à partir de la solution de la dichotomie."""
    lo = torch.full_like(flux, LOG_SUCTION_BOUNDS[0])
    hi = torch.full_like(flux, LOG_SUCTION_BOUNDS[1])
    q = flux.detach()
    with torch.no_grad():
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            wet = k_of(10.0 ** mid) > q
            lo = torch.where(wet, mid, lo)
            hi = torch.where(wet, hi, mid)
        psi0 = 10.0 ** (0.5 * (lo + hi))
        h = 1e-6 * psi0
        slope = (k_of(psi0 + h) - k_of(psi0 - h)) / (2.0 * h)
        slope = torch.where(slope < 0.0, slope, torch.full_like(slope, -1e-30))
    return psi0 - (k_of(psi0) - flux) / slope


def steady_profile(heights: Tensor, flux: Tensor, theta_of, k_of, points: int = PROFILE_POINTS) -> tuple[Tensor, Tensor]:
    """Eau ∫₀ʰ θ dy (m) et succion ψ(h) (m) aux hauteurs `heights` (N, G) au-dessus de la nappe, pour chaque flux de `flux` (N, F), m/j positif vers le bas ; sorties (N, F, G).

    `theta_of` et `k_of` prennent une succion (N, F, K) et rendent la teneur en eau et la conductivité (m/j) de même forme, leurs paramètres par colonne étant de forme (N, 1, 1)."""
    out_dtype = heights.dtype
    heights, flux = heights.double(), flux.double()
    n_col, n_flux = flux.shape
    c = SUCTION_STEP_M
    zero = torch.zeros_like(flux)[..., None]
    ks, theta_s = k_of(zero)[..., 0], theta_of(zero)[..., 0]
    # Flux égal ou supérieur à la conductivité à saturation : le profil reste saturé de la nappe au sommet, ψ = 0.
    saturated = flux >= ks
    flux = torch.where(saturated, 0.5 * ks, flux)
    positive = flux > 0.0
    # ψ* des flux positifs ; ailleurs une valeur finie quelconque, la branche n'étant pas retenue.
    q_pos = torch.where(positive, flux, torch.ones_like(flux))
    psi_star = torch.where(positive, limiting_suction(q_pos[..., None], k_of)[..., 0], torch.full_like(flux, SUCTION_MAX_M))
    x_end = torch.where(positive, torch.log1p(T_MAX * psi_star / c), torch.full_like(flux, math.log1p(SUCTION_MAX_M / c)))
    u = torch.linspace(0.0, 1.0, points, dtype=flux.dtype, device=flux.device)
    x = x_end[..., None] * u
    t = (c / psi_star[..., None]) * torch.expm1(x)
    psi = torch.where(positive[..., None], -psi_star[..., None] * torch.expm1(-t), c * torch.expm1(x))
    k = k_of(psi)
    theta = theta_of(psi)
    # dy/dψ = K / (K − q). Trapèzes en ψ à q ≤ 0, exacts à flux nul ; à q > 0, en t, dψ = (ψ* − ψ) dt, sur g = K (ψ* − ψ) / (K − q), borné et presque constant près de ψ*.
    gap = k - flux[..., None]
    gap = torch.where(positive[..., None], torch.clamp(gap, min=1e-300), gap)
    g = torch.where(positive[..., None], k * psi_star[..., None] * torch.exp(-t) / gap, k / gap)
    v = torch.where(positive[..., None], t, psi)
    dv = v[..., 1:] - v[..., :-1]
    y = torch.cat([torch.zeros_like(g[..., :1]), torch.cumsum(0.5 * (g[..., 1:] + g[..., :-1]) * dv, -1)], -1)
    tg = theta * g
    w = torch.cat([torch.zeros_like(g[..., :1]), torch.cumsum(0.5 * (tg[..., 1:] + tg[..., :-1]) * dv, -1)], -1)
    # Interpolation aux hauteurs demandées, ligne par ligne sur (N F).
    yf, wf, pf = y.reshape(n_col * n_flux, points), w.reshape(n_col * n_flux, points), psi.reshape(n_col * n_flux, points)
    hf = heights[:, None, :].expand(n_col, n_flux, -1).reshape(n_col * n_flux, -1)
    idx = torch.searchsorted(yf.detach().contiguous(), hf.detach().contiguous()).clamp(1, points - 1)
    lo = idx - 1
    y0, y1 = yf.gather(1, lo), yf.gather(1, idx)
    a = torch.clamp((hf - y0) / torch.clamp(y1 - y0, min=1e-300), 0.0, 1.0)
    pick = lambda v: v.gather(1, lo) * (1.0 - a) + v.gather(1, idx) * a
    suction, water = pick(pf), pick(wf)
    # Au-delà du dernier point : succion constante, eau à θ(ψ) par mètre.
    beyond = torch.clamp(hf - yf[:, -1:], min=0.0)
    water = water + theta.reshape(n_col * n_flux, points)[:, -1:] * beyond
    shape = (n_col, n_flux, hf.shape[1])
    water, suction = water.reshape(shape), suction.reshape(shape)
    full = saturated[..., None]
    water = torch.where(full, theta_s[..., None] * heights[:, None, :], water)
    suction = torch.where(full, torch.zeros_like(suction), suction)
    return water.to(out_dtype), suction.to(out_dtype)


def van_genuchten_profile(heights: Tensor, flux: Tensor, thetas: Tensor, theta_r: Tensor, alpha: Tensor, n: Tensor, ks: Tensor, points: int = PROFILE_POINTS) -> tuple[Tensor, Tensor]:
    """`steady_profile` avec la rétention de van Genuchten et la conductivité de Mualem ; paramètres par colonne (N,), ks en m/j."""
    e = lambda v: v.double()[:, None, None]
    theta_of = lambda s: hydrostatic._vg_theta(s, e(thetas), e(theta_r), e(alpha), e(n))
    k_of = lambda s: hydrostatic._vg_k(s, e(ks), e(alpha), e(n))
    return steady_profile(heights, flux, theta_of, k_of, points)
