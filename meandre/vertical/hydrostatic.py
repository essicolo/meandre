"""Profil d'équilibre hydrostatique d'une couche de sol (`column.lateral_transmissivity = "hydrostatic"`, 2026-11-25).

L'écoulement latéral de Dupuit coupait tout sous la capacité au champ : épaisseur saturée h = z (θ − θ_fc) / (θ_s − θ_fc), nulle en dessous, d'où une porte sur une succion conventionnelle (−33 kPa). Ici la couche est supposée à l'équilibre hydrostatique au-dessus d'une nappe perchée de hauteur w au-dessus de sa base, hypothèse des modèles de bassin de Koster et al. (2000, JGR 105) et de Niu et al. (2005, SIMTOP) : à la hauteur y, la succion vaut s = y − w, la teneur en eau θ_vG(s) (θ_s sous la nappe) et la conductivité K_vG(s) (K_sat sous la nappe). La teneur en eau moyenne de la couche,

    θ̄(w) = [max(w, 0) θ_s + ∫ θ_vG(s) ds] / z,

et la transmissivité,

    T(w) = max(w, 0) K_sat + ∫ K_vG(s) ds   (m²/h),

les intégrales courant sur s de max(−w, 0) à z − w, sont tabulées sur une grille de w ; à chaque sous-pas la teneur en eau courante donne T et l'épaisseur saturée h = max(w, 0) par interpolation. L'écoulement latéral de Dupuit-Forchheimer s'écrit alors q = f T (sin β + 2 h / L) / L : il ne s'arrête plus à un seuil, la part non saturée conduisant peu et la part saturée beaucoup, sans discontinuité. La capacité au champ et le point de flétrissement ne servent plus qu'à fixer la courbe de rétention (`vg_through`).
"""
from __future__ import annotations

import torch

from meandre.utils import settings
from torch import Tensor

from meandre.hydrotel.bv3c2 import gauss_legendre

# Grille de la hauteur de nappe w : de la surface (couche saturée) à la base, puis sous la base jusqu'à 100 m (couche très sèche).
N_ABOVE = 16
DEPTHS_BELOW_M = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)
QUADRATURE_POINTS = 24


def _safe_pow(x, p):
    """x^p pour x ≥ 0, nul en x = 0 avec une dérivée finie (0^p a une dérivée en p infinie ou indéterminée, ce qui rendait le gradient NaN au sommet de la grille, où la succion est nulle)."""
    pos = x > 0.0
    return torch.where(pos, torch.where(pos, x, torch.ones_like(x)).pow(p), torch.zeros_like(x))


def _effective_saturation(s, alpha, n):
    m = 1.0 - 1.0 / n
    return (1.0 + _safe_pow(alpha * s, n)).pow(-m)


def _vg_theta(s, thetas, theta_r, alpha, n):
    return theta_r + (thetas - theta_r) * _effective_saturation(s, alpha, n)


def _vg_k(s, ks, alpha, n):
    m = 1.0 - 1.0 / n
    se = _effective_saturation(s, alpha, n).clamp(1e-12, 1.0)
    return ks * se.sqrt() * (1.0 - _safe_pow((1.0 - se.pow(1.0 / m)).clamp(min=0.0), m)).pow(2.0)


def table(z: Tensor, thetas: Tensor, theta_r: Tensor, alpha: Tensor, n: Tensor, ks: Tensor, decay_length: Tensor | None = None, bed_height: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """θ̄, T (m²/h si ks en m/h) et h sur la grille des hauteurs de nappe, (N, G), θ̄ croissant le long de G. Tous les arguments sont par tronçon, (N,).

    `decay_length` (m, par tronçon, column.conductivity_decay, 2026-11-28) : la conductivité à saturation décroît en exp(−d / e) avec la profondeur d sous le sommet de la couche, forme de Fan et al. (2013, Science 339, éq. S5, K = K0 exp(−z'/f) sous le sol) ; la partie saturée de hauteur h donne K e [exp(−(z − h) / e) − exp(−z / e)] et la transmissivité reste bornée par K e quelle que soit l'épaisseur. Absent, conductivité uniforme.

    `bed_height` (m, par tronçon, column.river_bed_depth, 2026-12-01) : hauteur du lit de la rivière au-dessus de la base de la couche, b = z_base − d, bornée à [0, z]. L'eau sous le lit ne s'écoule pas vers le tronçon : la transmissivité n'intègre K que de y = b au sommet, T_b(w) = max(w − b, 0) K_sat + ∫ K_vG(s) ds, s de max(b − w, 0) à z − w, et l'épaisseur rendue est celle de la nappe au-dessus du lit, max(w − b, 0), qui donne la charge motrice 2 h / L. θ̄ reste l'intégrale sur toute la couche. Absent, b = 0 : la rivière à la base de la couche.

    Sous gradient, la quadrature est recalculée à la rétropropagation au lieu d'être gardée : ses intermédiaires (N, G, Q) pèsent 2,2 Go par couche à la taille de la province (27 834 tronçons, float32) et restaient en mémoire pendant tout le bloc. Valeurs et gradients identiques."""
    args = (z, thetas, theta_r, alpha, n, ks, decay_length, bed_height)
    if torch.is_grad_enabled() and any(a is not None and a.requires_grad for a in args):
        from torch.utils.checkpoint import checkpoint
        return checkpoint(_table, *args, use_reentrant=False)
    return _table(*args)


def _water_table_grid(z: Tensor) -> Tensor:
    """Grille des hauteurs de nappe w au-dessus de la base de la couche, (N, G), croissante : sous la base jusqu'à 100 m, puis de la base au sommet."""
    u = torch.linspace(0.0, 1.0, N_ABOVE, dtype=z.dtype, device=z.device)
    below = -torch.tensor(DEPTHS_BELOW_M, dtype=z.dtype, device=z.device)
    return torch.cat([below.flip(0)[None, :].expand(z.shape[0], -1), u[None, :] * z[:, None]], dim=1)


def top_suction(theta: Tensor, theta_bar: Tensor, z: Tensor) -> Tensor:
    """Succion au sommet de la couche à l'équilibre hydrostatique, z − w (m), w la hauteur de la nappe au-dessus de la base lue dans la table θ̄(w) à la teneur en eau `theta` (column.interface_suction = hydrostatic_top, 2026-11-28). Nulle quand la couche est saturée, z + 100 m au plus sec de la grille."""
    w = _water_table_grid(z)
    g = theta_bar.shape[1]
    idx = torch.searchsorted(theta_bar.contiguous(), theta.detach()[:, None].contiguous()).squeeze(1).clamp(1, g - 1)
    lo = idx - 1
    t0, t1 = theta_bar.gather(1, lo[:, None]).squeeze(1), theta_bar.gather(1, idx[:, None]).squeeze(1)
    a = torch.clamp((theta - t0) / torch.clamp(t1 - t0, min=1e-12), 0.0, 1.0)
    w_theta = w.gather(1, lo[:, None]).squeeze(1) * (1.0 - a) + w.gather(1, idx[:, None]).squeeze(1) * a
    return z - w_theta


def _table(z: Tensor, thetas: Tensor, theta_r: Tensor, alpha: Tensor, n: Tensor, ks: Tensor, decay_length: Tensor | None = None, bed_height: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    w = _water_table_grid(z)
    pairs = gauss_legendre(QUADRATURE_POINTS)
    xq = torch.tensor([x for x, _ in pairs], dtype=z.dtype, device=z.device)
    wq = torch.tensor([w for _, w in pairs], dtype=z.dtype, device=z.device)
    s0 = torch.clamp(-w, min=0.0)
    s1 = z[:, None] - w
    half = 0.5 * (s1 - s0)
    s = s0[..., None] + half[..., None] * (xq + 1.0)                                                   # (N, G, Q)
    exp = lambda v: v[:, None, None]
    theta_int = half * (_vg_theta(s, exp(thetas), exp(theta_r), exp(alpha), exp(n)) * wq).sum(-1)
    k_point = _vg_k(s, exp(ks), exp(alpha), exp(n))
    h = torch.clamp(w, min=0.0)
    if decay_length is None:
        saturated = h * ks[:, None]
    else:
        e = decay_length[:, None]
        # Profondeur sous le sommet de la couche au point de quadrature : z − y, y = w + s la hauteur au-dessus de la base.
        k_point = k_point * torch.exp(-(z[:, None, None] - w[..., None] - s) / e[..., None])
        # K e [exp(−(z − h)/e) − exp(−z/e)], ecrit avec expm1 : la difference directe perd sa precision en float32 quand e est grand.
        saturated = ks[:, None] * e * torch.exp(-z[:, None] / e) * torch.expm1(h / e)
    k_int = half * (k_point * wq).sum(-1)
    theta_bar = (h * thetas[:, None] + theta_int) / z[:, None]
    if bed_height is not None:
        # Lit de la rivière à la hauteur b au-dessus de la base : K intégrée de b au sommet seulement.
        b = torch.minimum(torch.clamp(bed_height, min=0.0), z)[:, None]
        sb0 = torch.clamp(b - w, min=0.0)
        half_b = 0.5 * (s1 - sb0)
        sb = sb0[..., None] + half_b[..., None] * (xq + 1.0)
        kb_point = _vg_k(sb, exp(ks), exp(alpha), exp(n))
        hb = torch.clamp(w - b, min=0.0)
        if decay_length is None:
            saturated = hb * ks[:, None]
        else:
            kb_point = kb_point * torch.exp(-(z[:, None, None] - w[..., None] - sb) / e[..., None])
            saturated = ks[:, None] * e * torch.exp(-z[:, None] / e) * (torch.expm1(torch.maximum(h, b) / e) - torch.expm1(b / e))
        k_int = half_b * (kb_point * wq).sum(-1)
        h = hb
    transmissivity = saturated + k_int
    return theta_bar, transmissivity, h


def interpolate(theta: Tensor, theta_bar: Tensor, transmissivity: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
    """T et h à la teneur en eau `theta` (N,), interpolation linéaire dans la table ; bornés aux extrémités de la grille."""
    g = theta_bar.shape[1]
    idx = torch.searchsorted(theta_bar.contiguous(), theta.detach()[:, None].contiguous()).squeeze(1).clamp(1, g - 1)
    lo = idx - 1
    t0, t1 = theta_bar.gather(1, lo[:, None]).squeeze(1), theta_bar.gather(1, idx[:, None]).squeeze(1)
    a = torch.clamp((theta - t0) / torch.clamp(t1 - t0, min=1e-12), 0.0, 1.0)
    pick = lambda v: v.gather(1, lo[:, None]).squeeze(1) * (1.0 - a) + v.gather(1, idx[:, None]).squeeze(1) * a
    t, hh = pick(transmissivity), pick(h)
    if settings.get("column.hydrostatic_saturated_top"):
        # Couche saturee : nappe au sommet, T et h du sommet de la table, sans dependre des bornes du dernier segment (R690).
        top = theta.detach() >= theta_bar[:, -1].detach()
        t = torch.where(top, transmissivity[:, -1], t)
        hh = torch.where(top, h[:, -1], hh)
    return t, hh
