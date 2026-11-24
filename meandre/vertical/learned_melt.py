"""Terme de fonte appris (`snow.learned_melt`), ajouté à la fonte du degré-jour, monotone et nul au départ.

Motif (registre R392). Contre la fonte mesurée aux sites du réseau de neige au sol (50 sites, mars à juin, 10 059 jours-sites), la loi du degré-jour réajustée laisse 4,2 mm/j d'erreur sur 7,2 de fonte moyenne. Une fonction monotone de la météo du jour la ramène à 3,4 mm/j aux sites retirés et à 3,5 sur un territoire jamais vu. La loi du degré-jour ne fond pas sous son seuil, alors qu'il fond un jour sur trois sous −5 °C de moyenne, sous un rayonnement net de 8 à 9 MJ/m²/j : c'est la fonte radiative, que la température moyenne ne voit pas.

Forme. Énergie de fonte supplémentaire, en équivalent d'eau (m/j) : e = exp(a) · softplus(Σ_k w_k tanh(Σ_i u_ki x_i + b_k) + c). Entrées x : température moyenne, température maximale, rayonnement net, vent, pression de vapeur, mises à l'échelle. Les poids u des trois premières et les poids w de sortie sont positifs (softplus), donc e croît avec la température et le rayonnement. Le vent et la vapeur entrent sans contrainte de signe. Un seul jeu de poids pour toute la province : le conditionnement spatial nuit au territoire retiré (R389, R391, R392). exp(a) part de 1e-8 m/j : la passe avant de départ est celle du modèle sans le terme, à 0,1 µm d’eau par jour près.

L'énergie e (1 − albédo) entre dans le bilan de chaleur du manteau de chaque classe de couvert, comme la fonte du degré-jour : sur un manteau froid elle réchauffe d'abord, puis fond. Le bilan d'eau du manteau reste celui du clone.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

# Échelles des entrées : ordre de grandeur de chaque variable du forçage (°C, °C, MJ/m²/j, m/s, kPa).
INPUT_SCALES = (10.0, 10.0, 10.0, 4.0, 1.0)
MONOTONE_INPUTS = 3


class LearnedMelt(nn.Module):
    def __init__(self, hidden: int = 8, initial_scale_m_per_day: float = 1e-8) -> None:
        super().__init__()
        n_in = len(INPUT_SCALES)
        g = torch.Generator().manual_seed(0)
        self.raw_u_monotone = nn.Parameter(torch.randn(hidden, MONOTONE_INPUTS, generator=g) * 0.5)
        self.u_free = nn.Parameter(torch.randn(hidden, n_in - MONOTONE_INPUTS, generator=g) * 0.5)
        self.b = nn.Parameter(torch.zeros(hidden))
        self.raw_w = nn.Parameter(torch.zeros(hidden))
        self.c = nn.Parameter(torch.zeros(()))
        self.log_scale = nn.Parameter(torch.tensor(math.log(initial_scale_m_per_day)))
        self.register_buffer("scales", torch.tensor(INPUT_SCALES))

    def forward(self, tmin: Tensor, tmax: Tensor, radiation: Tensor, wind: Tensor, vapour: Tensor) -> Tensor:
        """Énergie de fonte supplémentaire, en m d'eau par jour, par nœud."""
        x = torch.stack([0.5 * (tmin + tmax), tmax, radiation, wind, vapour], dim=-1) / self.scales.to(tmin.dtype)
        u = torch.cat([nn.functional.softplus(self.raw_u_monotone), self.u_free], dim=1).to(tmin.dtype)
        h = torch.tanh(x @ u.T + self.b.to(tmin.dtype))
        z = h @ nn.functional.softplus(self.raw_w).to(tmin.dtype) + self.c.to(tmin.dtype)
        return torch.exp(self.log_scale).to(tmin.dtype) * nn.functional.softplus(z)
