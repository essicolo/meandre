"""Stocks conservatifs commandés par un réseau récurrent (2026-12-09).

Par tronçon, quatre stocks d'eau en mm rapportés à la surface de terre du tronçon : neige, zone racinaire, versant, nappe. Un réseau récurrent (GRU) à poids communs lit le forçage du jour et un vecteur tiré des attributs du tronçon. Il ne sort que des termes de porte : il ne porte jamais d'eau et ne lit pas les prélèvements. Avec `gru_reads_stores`, il avance jour par jour dans la boucle des stocks et lit leur niveau, si bien que son état caché et les stocks forment ensemble l'état du tronçon ; sinon il ne lit que le forçage et ses termes se calculent pour toute la série en un appel. Chaque flux est une fraction, comprise entre 0 et 1, du stock d'où l'eau sort : aucun stock ne devient négatif et le bilan ferme par construction.

Flux du jour, dans l'ordre :
- la précipitation se partage en neige et pluie, part de neige sigmoïde(g − k T), décroissante avec la température T ;
- la neige fond d'une part sigmoïde(g + k T) du stock, croissante avec T ;
- l'apport au sol (pluie et fonte) ruisselle pour une part qui croît avec le remplissage de la zone racinaire, le reste y entre ;
- l'évapotranspiration réelle vaut l'ETP fois une part croissante du remplissage, bornée par l'eau présente : elle ne dépasse jamais l'ETP ;
- la zone racinaire percole vers le versant ;
- le versant se vide d'une part au moins égale à l'inverse de son temps de séjour maximal, partagée entre écoulement hypodermique et recharge de la nappe ;
- la nappe reçoit la recharge, perd le pompage imposé tant qu'elle a de l'eau, puis rend le débit de base.

Nappe : dS/dt = −c S^n, loi fixe dans le temps, dont le taux c vient des attributs du tronçon et l'exposant n de la configuration (n = 2, Dupuit-Boussinesq ; 2,27 en médiane des récessions observées). Le pas d'un jour est la solution exacte S (1 + (n − 1) c S^(n−1))^(−1/(n−1)), stable pour tout stock. Le réseau récurrent n'a aucune porte sur elle : après une période sèche, le débit ne peut venir que du stock, et un pompage constant réduit à terme le débit de base d'autant.

Une porte qui lit un stock s'écrit sigmoïde(g_t + h(s)), s le stock rapporté à sa capacité, h une somme de sigmoïdes à poids et pentes positifs, donc croissante. g_t sort du réseau récurrent ; les poids, pentes et seuils de h, les capacités et le taux de la nappe sortent d'un réseau sur les attributs, fixes dans le temps. Les termes g_t se calculent pour toute la série en un appel ; la boucle des jours ne porte que des opérations élément par élément.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

RECURRENT_GATES = ("snowfall", "melt", "runoff", "et", "root", "hillslope", "split")
STORE_GATES = ("runoff", "et", "root", "hillslope")  # portes qui lisent un remplissage
SNOW, ROOT, HILLSLOPE, GROUNDWATER = range(4)
FLUXES = ("q_fast", "q_interflow", "q_base", "etr", "recharge", "pumping_taken", "melt", "snowfall")


@dataclass(frozen=True)
class GatedStoresConfig:
    n_forcing: int  # canaux du forçage lus par le réseau récurrent
    n_static: int  # attributs du tronçon
    hidden: int  # unités de la GRU
    latent_dim: int  # taille du vecteur du tronçon
    static_hidden: int  # neurones du réseau des attributs
    n_monotone: int  # sigmoïdes de la part croissante de chaque porte
    root_capacity_mm: float  # capacité de référence de la zone racinaire
    hillslope_capacity_mm: float  # capacité de référence du versant
    hillslope_max_residence_days: float  # temps de séjour maximal de l'eau du versant
    groundwater_exponent: float  # n de dS/dt = −c S^n
    groundwater_storage_ref_mm: float  # stock de nappe auquel se lit le débit de base de référence
    groundwater_baseflow_ref_mm_day: float  # débit de base à ce stock, valeur de départ
    groundwater_rate_log_range: float  # le taux d'un tronçon s'écarte au plus de ce facteur (en logarithme) de la valeur commune
    capacity_log_range: float  # idem pour les capacités
    temperature_scale_c: float  # échelle de la température dans les portes de neige
    groundwater_floor_mm: float = 1e-3  # plancher du stock dans la puissance de la loi de vidange, mm
    gate_chunk_days: int = 365  # la GRU se calcule par tranches de cette longueur, recalculées au retour du gradient
    compile_step: bool = False  # pas journalier compilé par torch.compile : mêmes calculs, opérations fusionnées
    split_reads_hillslope: bool = False  # le partage entre écoulement hypodermique et recharge lit le remplissage du versant (porte croissante), au lieu du seul réseau récurrent
    gru_reads_stores: bool = False  # vrai : la GRU avance jour par jour dans la boucle des stocks et lit leur niveau ; son état caché fait partie de l'état du tronçon
    snow_scale_mm: float = 100.0  # échelle du stock de neige lu par la GRU, log(1 + S / échelle)


@dataclass
class StaticLaws:
    """Ce que le réseau des attributs fixe pour chaque tronçon."""
    latent: torch.Tensor  # (N, L)
    capacity: torch.Tensor  # (N, 2) capacités de la zone racinaire et du versant, mm
    weight: torch.Tensor  # (N, 4, J) poids positifs des sigmoïdes de chaque porte à remplissage
    slope: torch.Tensor  # (N, 4, J) pentes positives
    knot: torch.Tensor  # (N, 4, J) seuils
    groundwater_rate: torch.Tensor  # (N,) c de dS/dt = −c S^n, mm^(1−n)/j


def groundwater_step(storage, rate, n: float, floor_mm: float):
    """Stock de la nappe après un jour de vidange dS/dt = −c S^n, solution exacte."""
    if n == 1.0:
        return storage * torch.exp(-rate)
    s = torch.clamp(storage, min=0.0)
    s_power = torch.clamp(s, min=floor_mm) ** (n - 1.0)  # S^(n-1) a une dérivée infinie en 0 quand n < 2 : plancher sous lequel le gradient de la puissance s'annule
    return s * (1.0 + (n - 1.0) * rate * s_power) ** (-1.0 / (n - 1.0))


def day_step(snow, root, hill, ground, f_snow, f_melt, split, g_store, precip, etp, pumping, gate_capacity, weight, slope, knot, rate, floor: float, n: float, floor_mm: float):
    """Un jour de la cellule. Rend les quatre stocks en fin de jour et les flux (8, N) dans l'ordre de FLUXES."""
    snowfall = f_snow * precip
    snow = snow + snowfall
    melt = f_melt * snow
    snow = snow - melt
    inflow = precip - snowfall + melt
    n_root = 3  # ruissellement, évapotranspiration et percolation lisent la zone racinaire ; les portes suivantes lisent le versant
    fill = torch.cat([root[:, None].expand(-1, n_root), hill[:, None].expand(-1, g_store.shape[-1] - n_root)], dim=-1) / gate_capacity
    f = torch.sigmoid(g_store + (weight * torch.sigmoid(slope * (fill[..., None] - knot))).sum(-1))
    q_fast = f[:, 0] * inflow
    root = root + inflow - q_fast
    etr = torch.minimum(etp * f[:, 1], root)
    root = root - etr
    perc = f[:, 2] * root
    root = root - perc
    hill = hill + perc
    drain = (floor + (1.0 - floor) * f[:, 3]) * hill
    hill = hill - drain
    interflow = (f[:, 4] if split is None else split) * drain  # avec la porte de partage à remplissage, un versant bas envoie son eau à la nappe
    recharge = drain - interflow
    ground = ground + recharge
    taken = torch.minimum(pumping, ground)
    ground = ground - taken
    left = groundwater_step(ground, rate, n, floor_mm)
    base = ground - left
    return snow, root, hill, left, torch.stack([q_fast, interflow, base, etr, recharge, taken, melt, snowfall])


class GatedStores(nn.Module):
    def __init__(self, config: GatedStoresConfig):
        super().__init__()
        self.config = config
        c = config
        self.encoder = nn.Sequential(nn.Linear(c.n_static, c.static_hidden), nn.SiLU(), nn.Linear(c.static_hidden, c.latent_dim))
        self.store_gates = STORE_GATES + ("split",) if c.split_reads_hillslope else STORE_GATES
        self.static_head = nn.Linear(c.latent_dim, 3 + 3 * len(self.store_gates) * c.n_monotone)
        if c.gru_reads_stores:
            self.recurrent_cell = nn.GRUCell(c.n_forcing + c.latent_dim + 4, c.hidden)  # forçage du jour, vecteur du tronçon, niveaux des quatre stocks
        else:
            self.recurrent = nn.GRU(c.n_forcing + c.latent_dim, c.hidden)
        self.gate_head = nn.Linear(c.hidden, len(RECURRENT_GATES))
        self.snowfall_slope_raw = nn.Parameter(torch.zeros(()))
        self.melt_slope_raw = nn.Parameter(torch.zeros(()))
        self.log_groundwater_rate = nn.Parameter(torch.zeros(()))
        self._day = torch.compile(day_step, dynamic=True) if c.compile_step else day_step

    def static_laws(self, static: torch.Tensor) -> StaticLaws:
        c = self.config
        latent = self.encoder(static)
        raw = self.static_head(latent)
        shape = (static.shape[0], len(self.store_gates), c.n_monotone)
        j = len(self.store_gates) * c.n_monotone
        reference = torch.tensor([c.root_capacity_mm, c.hillslope_capacity_mm], dtype=raw.dtype, device=raw.device)
        capacity = reference * torch.exp(c.capacity_log_range * torch.tanh(raw[:, :2]))
        rate_ref = c.groundwater_baseflow_ref_mm_day / c.groundwater_storage_ref_mm ** c.groundwater_exponent
        rate = rate_ref * torch.exp(self.log_groundwater_rate + c.groundwater_rate_log_range * torch.tanh(raw[:, 2]))
        weight = nn.functional.softplus(raw[:, 3:3 + j]).view(shape)
        slope = nn.functional.softplus(raw[:, 3 + j:3 + 2 * j]).view(shape)
        knot = raw[:, 3 + 2 * j:3 + 3 * j].view(shape)
        return StaticLaws(latent=latent, capacity=capacity, weight=weight, slope=slope, knot=knot, groundwater_rate=rate)

    def gate_terms(self, forcing: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Termes g_t des portes, (T, N, 7), pour toute la série. `forcing` (T, N, F) centré-réduit. Ni stock ni prélèvement n'entrent ici."""
        chunks, h = [], None
        for lo in range(0, forcing.shape[0], self.config.gate_chunk_days):
            x = torch.cat([forcing[lo:lo + self.config.gate_chunk_days], latent[None].expand(min(self.config.gate_chunk_days, forcing.shape[0] - lo), -1, -1)], dim=-1)
            if torch.is_grad_enabled():
                g, h = checkpoint(self._gate_chunk, x, h, use_reentrant=False) if h is not None else checkpoint(self._gate_chunk_first, x, use_reentrant=False)
            else:
                g, h = self._gate_chunk(x, h)
            chunks.append(g)
        return torch.cat(chunks)

    def _gate_chunk(self, x, h):
        hidden, h = self.recurrent(x, h)
        return self.gate_head(hidden), h

    def _gate_chunk_first(self, x):
        return self._gate_chunk(x, None)

    def initial_state(self, n_nodes: int, dtype=torch.float32, device=None) -> torch.Tensor:
        """Stocks vides, (N, 4) : neige, zone racinaire, versant, nappe ; suivis de l'état caché de la GRU, (N, 4 + H), quand elle lit les stocks."""
        width = 4 + (self.config.hidden if self.config.gru_reads_stores else 0)
        return torch.zeros(n_nodes, width, dtype=dtype, device=device)

    def groundwater_step(self, storage: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        """Stock de la nappe après un jour de vidange dS/dt = −c S^n, solution exacte."""
        return groundwater_step(storage, rate, self.config.groundwater_exponent, self.config.groundwater_floor_mm)

    def run(self, state: torch.Tensor, precip: torch.Tensor, temp: torch.Tensor, etp: torch.Tensor, gates, laws: StaticLaws, pumping: torch.Tensor, keep_states: bool = False, forcing=None):
        """Simule les jours de `precip` (T, N), mm/j. `gates` (T, N, 7) de `gate_terms` ; quand la GRU lit les stocks, `gates` vaut None et `forcing` (T, N, F) est l'entrée centrée-réduite de la GRU. `pumping` (T, N) en mm/j. Rend les flux en mm/j, (T, N), et l'état final (N, 4) ou (N, 4 + H)."""
        c = self.config
        t_scaled = temp / c.temperature_scale_c
        k_snow = nn.functional.softplus(self.snowfall_slope_raw)
        k_melt = nn.functional.softplus(self.melt_slope_raw)
        n_store = len(self.store_gates)
        floor = 1.0 / c.hillslope_max_residence_days
        gate_capacity = laws.capacity[:, [0, 0, 0] + [1] * (n_store - 3)]  # ruissellement, évapotranspiration et percolation lisent la zone racinaire ; la vidange et le partage du versant, le versant
        snow, root, hill, ground = state[:, :4].unbind(-1)
        hidden = state[:, 4:] if c.gru_reads_stores else None
        if c.gru_reads_stores:
            n = state.shape[0]
            scale = torch.cat([torch.full((n, 1), c.snow_scale_mm, dtype=state.dtype, device=state.device), laws.capacity.to(state.dtype), torch.full((n, 1), c.groundwater_storage_ref_mm, dtype=state.dtype, device=state.device)], dim=1)
        rate = laws.groundwater_rate
        fluxes, stores = [], []
        for day in range(precip.shape[0]):
            if c.gru_reads_stores:
                level = torch.log1p(torch.clamp(torch.stack([snow, root, hill, ground], dim=-1), min=0.0) / scale)
                hidden = self.recurrent_cell(torch.cat([forcing[day], laws.latent, level], dim=-1), hidden)
                g = self.gate_head(hidden)
            else:
                g = gates[day]
            f_snow = torch.sigmoid(g[:, 0] - k_snow * t_scaled[day])
            f_melt = torch.sigmoid(g[:, 1] + k_melt * t_scaled[day])
            split = None if c.split_reads_hillslope else torch.sigmoid(g[:, 6])
            snow, root, hill, ground, flux = self._day(snow, root, hill, ground, f_snow, f_melt, split, g[:, 2:2 + n_store], precip[day], etp[day], pumping[day], gate_capacity, laws.weight, laws.slope, laws.knot, rate, floor, c.groundwater_exponent, c.groundwater_floor_mm)
            fluxes.append(flux)
            if keep_states:
                stores.append(torch.stack([snow, root, hill, ground], dim=-1))
        stacked = torch.stack(fluxes)
        out = {k: stacked[:, i] for i, k in enumerate(FLUXES)}
        if keep_states:
            out["storage"] = torch.stack(stores)
        final = torch.stack([snow, root, hill, ground], dim=-1)
        return out, (final if hidden is None else torch.cat([final, hidden], dim=-1))
