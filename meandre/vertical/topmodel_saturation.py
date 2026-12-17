"""Part saturée d'un tronçon selon TOPMODEL généralisé, tirée de la distribution de l'indice topographique et du remplissage de la nappe, sans paramètre appris.

Avec une transmissivité en puissance du déficit, T = T0 (1 - D / Dm)^n (Ambroise, Beven et Freer 1996), l'hypothèse de régime permanent de TOPMODEL donne, en chaque point i, 1 - D_i / Dm = s x_i / E[x], où x = (a / tan beta)^(1/n) = exp(TWI / n) et s = 1 - D / Dm le remplissage moyen du tronçon. Le point est saturé quand D_i <= 0, donc quand TWI >= n ln E[x] - n ln s. La part saturée est la probabilité de ce dépassement sous la distribution de l'indice du tronçon. L'exposant de la récession d'un tel réservoir vaut b = 2 - 1 / n ; b = 1,5 mesuré sur les stations donne n = 2.

La distribution de l'indice est linéaire par morceaux entre des points mesurés (valeur, probabilité cumulée) et prolongée au-delà du dernier point, s'il laisse une probabilité, par une queue exponentielle dont le taux se déduit des deux derniers points : l'indice des tronçons est asymétrique, et une loi normale ajustée sur ses quantiles sous-estime de moitié à deux tiers la part au-dessus de 12 (169 bassins, mesuré le 2026-12-08). E[x] est dominé par cette queue, d'où l'exigence d'un taux supérieur à 1 / n.
"""
from __future__ import annotations

import torch
from torch import Tensor


class TwiDistribution:
    """Distribution de l'indice topographique par tronçon. `values` (n, k) croissant par ligne, `cdf` (n, k) non décroissant, le premier point à probabilité nulle. Au-delà du dernier point, survie S_k exp(-lambda (t - t_k)), lambda la pente du logarithme de la survie entre les deux derniers points, au moins `min_tail_rate`."""

    def __init__(self, values: Tensor, cdf: Tensor, min_tail_rate: float):
        assert bool((values[:, 1:] >= values[:, :-1]).all()), "valeurs non croissantes"
        assert bool((cdf[:, 1:] >= cdf[:, :-1]).all()), "probabilités cumulées décroissantes"
        self.values, self.cdf = values, cdf
        surv = 1.0 - cdf
        width = torch.clamp(values[:, -1] - values[:, -2], min=1e-9)
        rate = torch.log(torch.clamp(surv[:, -2], min=1e-12) / torch.clamp(surv[:, -1], min=1e-12)) / width  # sans queue (dernier point au maximum), un taux très grand et une queue nulle
        self.tail_rate = torch.clamp(rate, min=min_tail_rate)

    def survival(self, t: Tensor) -> Tensor:
        """Probabilité que l'indice dépasse t, t (n, M) ou (n,)."""
        squeeze = t.dim() == 1
        t = t[:, None] if squeeze else t
        v, s = self.values, 1.0 - self.cdf
        k = v.shape[1]
        idx = torch.searchsorted(v.detach().contiguous(), t.detach().contiguous()).clamp(1, k - 1)
        lo = idx - 1
        v0, v1 = v.gather(1, lo), v.gather(1, idx)
        a = torch.clamp((t - v0) / torch.clamp(v1 - v0, min=1e-9), 0.0, 1.0)
        inside = s.gather(1, lo) * (1.0 - a) + s.gather(1, idx) * a
        tail = s[:, -1:] * torch.exp(-self.tail_rate[:, None] * torch.clamp(t - v[:, -1:], min=0.0))
        out = torch.where(t >= v[:, -1:], tail, inside)
        out = torch.where(t <= v[:, :1], torch.ones_like(out), out)
        return out[:, 0] if squeeze else out

    def mean_exp(self, a: float) -> Tensor:
        """E[exp(a T)], a < taux de la queue : intégrale exacte sur chaque segment à densité uniforme, plus la queue exponentielle."""
        v, c = self.values, self.cdf
        dv = v[:, 1:] - v[:, :-1]
        dc = c[:, 1:] - c[:, :-1]
        seg = torch.where(dv > 1e-9, dc / torch.clamp(dv, min=1e-9) * (torch.exp(a * v[:, 1:]) - torch.exp(a * v[:, :-1])) / a, dc * torch.exp(a * v[:, 1:]))
        tail = (1.0 - c[:, -1]) * self.tail_rate * torch.exp(a * v[:, -1]) / (self.tail_rate - a)
        return seg.sum(1) + tail


class TopmodelSaturation:
    """Part saturée d'un tronçon en fonction du remplissage moyen s dans [0, 1] : survie de l'indice au seuil n ln E[exp(TWI / n)] - n ln s."""

    def __init__(self, twi: TwiDistribution, exponent: float, mean_x: Tensor | None = None):
        """`mean_x`, E[exp(TWI / n)] calculé sur les cellules quand on l'a, plus juste que l'intégrale de la distribution par morceaux."""
        self.twi, self.n = twi, exponent
        if mean_x is None:
            assert bool((twi.tail_rate > 1.0 / exponent).all()), "queue trop lourde : E[exp(TWI / n)] infini"
            mean_x = twi.mean_exp(1.0 / exponent)
        self.log_mean_x = torch.log(mean_x)

    def fraction(self, fill: Tensor, min_fill: float) -> Tensor:
        """`fill` (n,) ; `min_fill` évite le logarithme de zéro, la part y est déjà négligeable."""
        s = torch.clamp(fill, min=min_fill, max=1.0)
        return self.twi.survival(self.n * (self.log_mean_x - torch.log(s)))
