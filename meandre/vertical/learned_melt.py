"""Terme de fonte appris (`snow.learned_melt`), ajouté à la fonte du degré-jour, monotone et presque nul au départ.

Motif (registre R392). Contre la fonte mesurée aux sites du réseau de neige au sol (50 sites, mars à juin, 10 059 jours-sites), la loi du degré-jour réajustée laisse 4,2 mm/j d'erreur sur 7,2 de fonte moyenne. Une fonction monotone de la météo du jour la ramène à 3,4 mm/j aux sites retirés et à 3,5 sur un territoire jamais vu. La loi du degré-jour ne fond pas sous son seuil, alors qu'il fond un jour sur trois sous −5 °C de moyenne, sous un rayonnement net de 8 à 9 MJ/m²/j : c'est la fonte radiative, que la température moyenne ne voit pas.

Forme. Énergie de fonte supplémentaire, en équivalent d'eau (m/j) : e = 1 mm/j · max(a, 0) · softplus(Σ_k w_k tanh(Σ_i u_ki x_i + b_k) + c). Entrées x : température moyenne, température maximale, rayonnement net, vent, pression de vapeur, mises à l'échelle. Les poids u des trois premières et les poids w de sortie sont positifs (softplus), donc e croît avec la température et le rayonnement. Le vent et la vapeur entrent sans contrainte de signe. Un seul jeu de poids pour toute la province : le conditionnement spatial nuit au territoire retiré (R389, R391, R392). L'amplitude a est linéaire et part de 0,002 : la passe avant de départ ajoute moins d'un centième de millimètre par jour, et le gradient de chaque poids reste au-dessus de l'epsilon d'Adam. Une première écriture partait d'une échelle exponentielle de 1e-8 m/j ; ses gradients, de l'ordre de 1e-8 fois la sensibilité de la perte, étaient amortis par l'epsilon d'Adam, et le terme n'a pas bougé en quatre époques (R659).

L'énergie e (1 − albédo) entre dans le bilan de chaleur du manteau de chaque classe de couvert, comme la fonte du degré-jour : sur un manteau froid elle réchauffe d'abord, puis fond. Le bilan d'eau du manteau reste celui du clone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

# Échelles des entrées : ordre de grandeur de chaque variable du forçage (°C, °C, MJ/m²/j, m/s, kPa).
INPUT_SCALES = (10.0, 10.0, 10.0, 4.0, 1.0)
MONOTONE_INPUTS = 3


class LearnedMelt(nn.Module):
    def __init__(self, hidden: int = 8, unit_m_per_day: float = 1e-3, initial_amplitude: float = 0.002) -> None:
        super().__init__()
        n_in = len(INPUT_SCALES)
        g = torch.Generator().manual_seed(0)
        self.raw_u_monotone = nn.Parameter(torch.randn(hidden, MONOTONE_INPUTS, generator=g) * 0.5)
        self.u_free = nn.Parameter(torch.randn(hidden, n_in - MONOTONE_INPUTS, generator=g) * 0.5)
        self.b = nn.Parameter(torch.zeros(hidden))
        self.raw_w = nn.Parameter(torch.zeros(hidden))
        self.c = nn.Parameter(torch.zeros(()))
        self.unit = unit_m_per_day
        self.amplitude = nn.Parameter(torch.tensor(initial_amplitude))
        self.register_buffer("scales", torch.tensor(INPUT_SCALES))

    def forward(self, tmin: Tensor, tmax: Tensor, radiation: Tensor, wind: Tensor, vapour: Tensor) -> Tensor:
        """Énergie de fonte supplémentaire, en m d'eau par jour, par nœud."""
        x = torch.stack([0.5 * (tmin + tmax), tmax, radiation, wind, vapour], dim=-1) / self.scales.to(tmin.dtype)
        u = torch.cat([nn.functional.softplus(self.raw_u_monotone), self.u_free], dim=1).to(tmin.dtype)
        h = torch.tanh(x @ u.T + self.b.to(tmin.dtype))
        z = h @ nn.functional.softplus(self.raw_w).to(tmin.dtype) + self.c.to(tmin.dtype)
        return self.unit * torch.clamp(self.amplitude, min=0.0).to(tmin.dtype) * nn.functional.softplus(z)


# Sonde de l'énergie de fonte (probe.melt_energy). Bornes des classes : température moyenne du jour (°C), rayonnement net (MJ/m²/j) ; les classes extrêmes sont ouvertes.
PROBE_T_EDGES = tuple(-20.0 + 2.5 * k for k in range(15))
PROBE_RN_EDGES = tuple(-5.0 + 2.5 * k for k in range(13))


class MeltEnergyProbe(nn.Module):
    """Sonde de gradient : où la perte demande-t-elle plus ou moins d'énergie de fonte.

    Une énergie de fonte supplémentaire, constante par classe (mois, température moyenne, rayonnement net), nulle au départ, entre dans le bilan de chaleur du manteau comme le terme appris. Le gradient de la perte par rapport à chaque classe est cumulé sur tous les blocs et écrit dans un fichier npz à chaque passe arrière : un gradient positif dit que plus de fonte dans cette classe augmente la perte. Le nombre de jours-tronçons enneigés par classe est compté sur les passes avec gradient.
    """

    def __init__(self, output: str, unit_m_per_day: float = 1e-3, per_node_day: bool = False) -> None:
        super().__init__()
        self.output = output
        self.unit = unit_m_per_day
        # Variante par jour de l'année et par tronçon (probe.melt_energy_node_day), créée au premier appel : situe un gradient isolé.
        self.per_node_day = per_node_day
        self.snow_learn_probe_node_day = None
        n = 12 * (len(PROBE_T_EDGES) + 1) * (len(PROBE_RN_EDGES) + 1)
        self.snow_learn_probe = nn.Parameter(torch.zeros(n))
        self.register_buffer("grad_sum", torch.zeros(n, dtype=torch.float64))
        self.register_buffer("count", torch.zeros(n, dtype=torch.float64))
        self.snow_learn_probe.register_hook(self._accumulate)
        # Part de chaque bloc d'entraînement : premier jour du bloc (indice du forçage) et gradient apporté.
        self._since_block = torch.zeros(n, dtype=torch.float64)
        self.block_start: list[int] = []
        self.block_grad: list = []

    def _accumulate(self, g: Tensor) -> None:
        with torch.no_grad():
            self.grad_sum += g.detach().to(torch.float64)
            self._since_block = self._since_block.to(g.device) + g.detach().to(torch.float64)
        self._save()

    def record_block(self, block_start: int) -> None:
        """Range le gradient apporté depuis le bloc précédent sous le premier jour de ce bloc."""
        self.block_start.append(int(block_start))
        self.block_grad.append(self._since_block.cpu().numpy().copy())
        self._since_block = torch.zeros_like(self._since_block)
        self._save()

    def _save(self) -> None:
        import numpy as np
        shape = (12, len(PROBE_T_EDGES) + 1, len(PROBE_RN_EDGES) + 1)
        blocks = np.array(self.block_grad).reshape((-1,) + shape) if self.block_grad else np.zeros((0,) + shape)
        extra = {}
        if getattr(self, "grad_node_day", None) is not None:
            # Les cent cases (jour de l'année, tronçon) au plus fort gradient, et les totaux par tronçon et par jour.
            g = self.grad_node_day
            top = torch.topk(g.abs().reshape(-1), k=min(100, g.numel()))
            extra = {"top_day": (top.indices // g.shape[1]).cpu().numpy() + 1, "top_node": (top.indices % g.shape[1]).cpu().numpy(), "top_grad": g.reshape(-1)[top.indices].cpu().numpy(), "node_total": g.abs().sum(0).cpu().numpy(), "day_total": g.abs().sum(1).cpu().numpy()}
        np.savez(self.output, grad=self.grad_sum.cpu().numpy().reshape(shape), count=self.count.cpu().numpy().reshape(shape), t_edges=np.array(PROBE_T_EDGES), rn_edges=np.array(PROBE_RN_EDGES), unit_m_per_day=self.unit, block_start=np.array(self.block_start, dtype=np.int64), block_grad=blocks, **extra)

    def forward(self, tmin: Tensor, tmax: Tensor, radiation: Tensor, doy: Tensor, snow_mm: Tensor) -> Tensor:
        """Énergie de fonte de la sonde, en m d'eau par jour, par nœud (nulle tant que la sonde n'apprend pas)."""
        t_edges = torch.tensor(PROBE_T_EDGES, dtype=tmin.dtype, device=tmin.device)
        rn_edges = torch.tensor(PROBE_RN_EDGES, dtype=tmin.dtype, device=tmin.device)
        i_t = torch.bucketize(0.5 * (tmin + tmax), t_edges)
        i_rn = torch.bucketize(radiation, rn_edges)
        month = torch.clamp(torch.floor((doy - 1.0) / 30.44), 0, 11).to(torch.long).expand_as(i_t)
        idx = (month * (len(PROBE_T_EDGES) + 1) + i_t) * (len(PROBE_RN_EDGES) + 1) + i_rn
        if torch.is_grad_enabled():
            with torch.no_grad():
                self.count.index_add_(0, idx.reshape(-1), (snow_mm > 0).reshape(-1).to(torch.float64))
        out = self.unit * self.snow_learn_probe.to(tmin.dtype)[idx]
        if self.per_node_day:
            if self.snow_learn_probe_node_day is None:
                self.snow_learn_probe_node_day = nn.Parameter(torch.zeros(366, tmin.shape[-1], device=tmin.device))
                self.snow_learn_probe_node_day.register_hook(self._accumulate_node_day)
                self.register_buffer("grad_node_day", torch.zeros(366, tmin.shape[-1], device=tmin.device, dtype=torch.float64))
            day = torch.clamp(doy.to(torch.long) - 1, 0, 365).reshape(-1)[0]
            out = out + self.unit * self.snow_learn_probe_node_day[day].to(tmin.dtype)
        return out

    def _accumulate_node_day(self, g: Tensor) -> None:
        with torch.no_grad():
            self.grad_node_day += g.detach().to(torch.float64)
