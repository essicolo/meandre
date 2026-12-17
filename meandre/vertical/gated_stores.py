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

Variante à cellules de masse (`mass_cells` > 0, avec `gru_reads_stores`), sur le modèle du LSTM conservatif de Hoedt et al. (2021) : la zone racinaire et le versant sont remplacés par K cellules d'eau en mm. Chaque jour, la pluie et la fonte se répartissent entre les cellules (softmax), l'eau des cellules se redistribue entre elles (matrice stochastique par ligne), puis chaque cellule rend une part sigmoïde de son eau, partagée (softmax) entre la rivière, l'évapotranspiration et la recharge de la nappe. L'évapotranspiration totale est bornée par l'ETP ; ce qui la dépasse retourne aux cellules d'où il venait. Neige et nappe gardent leurs lois. Avec `groundwater_et_gate`, la demande d'évaporation que les cellules ne satisfont pas (ETP moins ETR des cellules) est prise à la nappe pour une part sigmoïde d'une sortie de plus de la GRU, au plus l'eau de la nappe : c'est la remontée capillaire et le prélèvement des racines dans la frange saturée, sans quoi le débit d'été d'une nappe ne répond pas à la sécheresse de l'été même. L'ETR totale reste bornée par l'ETP. Toutes les fractions sortent de la GRU qui lit le niveau de chaque stock : le bilan ferme par construction et la réponse aux pluies n'a pas de forme imposée.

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
    mass_cells: int = 0  # K > 0 : K cellules de masse remplacent la zone racinaire et le versant (exige gru_reads_stores)
    mass_output_bias: float = 0.0  # biais de départ de la porte de sortie des cellules ; négatif, les cellules gardent leur eau au départ
    gru_reads_groundwater: bool = True  # faux : la GRU des cellules de masse ne lit pas le stock de la nappe ; un pompage en nappe ne change alors ni les portes ni les cellules, seulement la nappe et le débit de base
    groundwater_et_gate: bool = False  # vrai (cellules de masse) : la demande d'évaporation non satisfaite par les cellules est prise à la nappe pour une part sigmoïde d'une sortie de plus de la GRU
    groundwater_et_bias: float = 0.0  # biais de départ de cette porte ; −2 : 12 % de la demande non satisfaite au départ
    groundwater_rate_extra_log_range: float = 0.0  # > 0 : le logarithme du taux de la nappe reçoit en plus un terme par tronçon borné par cette valeur, d'une tête nulle au départ (même modèle au départ, plage élargie à groundwater_rate_log_range + cette valeur)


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
        assert c.gru_reads_groundwater or c.mass_cells > 0, "gru_reads_groundwater = false n'est codé que pour les cellules de masse"
        assert not c.groundwater_et_gate or c.mass_cells > 0, "groundwater_et_gate n'est codé que pour les cellules de masse"
        if c.mass_cells > 0:
            assert c.gru_reads_stores, "les cellules de masse sont commandées par la GRU qui lit les stocks"
            k = c.mass_cells
            self.recurrent_cell = nn.GRUCell(c.n_forcing + c.latent_dim + k + 1 + int(c.gru_reads_groundwater), c.hidden)  # forçage du jour, vecteur du tronçon, niveaux de la neige, des K cellules et, si lue, de la nappe
            self.gate_head = nn.Linear(c.hidden, 2 + k + k * k + k + 3 * k + int(c.groundwater_et_gate))  # neige (2), entrée (K), redistribution (K x K), sortie (K), destinations (K x 3), et si posée la porte de l'évaporation prise à la nappe, en dernier
            nn.init.zeros_(self.gate_head.bias)
            nn.init.constant_(self.gate_head.bias[2 + k + k * k:2 + 2 * k + k * k], c.mass_output_bias)
            if c.groundwater_et_gate:
                nn.init.constant_(self.gate_head.bias[-1:], c.groundwater_et_bias)
        elif c.gru_reads_stores:
            self.recurrent_cell = nn.GRUCell(c.n_forcing + c.latent_dim + 4, c.hidden)  # forçage du jour, vecteur du tronçon, niveaux des quatre stocks
            self.gate_head = nn.Linear(c.hidden, len(RECURRENT_GATES))
        else:
            self.recurrent = nn.GRU(c.n_forcing + c.latent_dim, c.hidden)
            self.gate_head = nn.Linear(c.hidden, len(RECURRENT_GATES))
        self.snowfall_slope_raw = nn.Parameter(torch.zeros(()))
        self.melt_slope_raw = nn.Parameter(torch.zeros(()))
        self.log_groundwater_rate = nn.Parameter(torch.zeros(()))
        if c.groundwater_rate_extra_log_range > 0.0:
            self.rate_extra_head = nn.Linear(c.latent_dim, 1)
            nn.init.zeros_(self.rate_extra_head.weight)
            nn.init.zeros_(self.rate_extra_head.bias)
        self._day = torch.compile(day_step, dynamic=True) if c.compile_step else day_step

    def static_laws(self, static: torch.Tensor, code: torch.Tensor | None = None) -> StaticLaws:
        """Lois du tronçon tirées de ses attributs. `code` (N, latent_dim), facultatif : vecteur ajouté à celui que les attributs prédisent (champ spatial par noyau, appris aux bassins jaugés)."""
        c = self.config
        latent = self.encoder(static)
        if code is not None:
            latent = latent + code
        raw = self.static_head(latent)
        shape = (static.shape[0], len(self.store_gates), c.n_monotone)
        j = len(self.store_gates) * c.n_monotone
        reference = torch.tensor([c.root_capacity_mm, c.hillslope_capacity_mm], dtype=raw.dtype, device=raw.device)
        capacity = reference * torch.exp(c.capacity_log_range * torch.tanh(raw[:, :2]))
        rate_ref = c.groundwater_baseflow_ref_mm_day / c.groundwater_storage_ref_mm ** c.groundwater_exponent
        log_rate = self.log_groundwater_rate + c.groundwater_rate_log_range * torch.tanh(raw[:, 2])
        if c.groundwater_rate_extra_log_range > 0.0:
            log_rate = log_rate + c.groundwater_rate_extra_log_range * torch.tanh(self.rate_extra_head(latent)[:, 0])
        rate = rate_ref * torch.exp(log_rate)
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
        """Stocks vides, (N, 4) : neige, zone racinaire, versant, nappe ; suivis de l'état caché de la GRU, (N, 4 + H), quand elle lit les stocks. Avec les cellules de masse : neige, nappe, K cellules, état caché, (N, 2 + K + H)."""
        c = self.config
        width = (2 + c.mass_cells if c.mass_cells > 0 else 4) + (c.hidden if c.gru_reads_stores else 0)
        return torch.zeros(n_nodes, width, dtype=dtype, device=device)

    def groundwater_step(self, storage: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        """Stock de la nappe après un jour de vidange dS/dt = −c S^n, solution exacte."""
        return groundwater_step(storage, rate, self.config.groundwater_exponent, self.config.groundwater_floor_mm)

    def run(self, state: torch.Tensor, precip: torch.Tensor, temp: torch.Tensor, etp: torch.Tensor, gates, laws: StaticLaws, pumping: torch.Tensor, keep_states: bool = False, forcing=None):
        """Simule les jours de `precip` (T, N), mm/j. `gates` (T, N, 7) de `gate_terms` ; quand la GRU lit les stocks, `gates` vaut None et `forcing` (T, N, F) est l'entrée centrée-réduite de la GRU. `pumping` (T, N) en mm/j. Rend les flux en mm/j, (T, N), et l'état final (N, 4) ou (N, 4 + H)."""
        c = self.config
        if c.mass_cells > 0:
            return self._run_mass(state, precip, temp, etp, laws, pumping, keep_states, forcing)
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

    def _run_mass(self, state, precip, temp, etp, laws: StaticLaws, pumping, keep_states, forcing):
        """Boucle des jours de la variante à cellules de masse. Mêmes entrées et sorties que `run` ; `storage` porte la neige, la somme des cellules, zéro et la nappe."""
        c = self.config
        k = c.mass_cells
        n = state.shape[0]
        t_scaled = temp / c.temperature_scale_c
        k_snow = nn.functional.softplus(self.snowfall_slope_raw)
        k_melt = nn.functional.softplus(self.melt_slope_raw)
        snow, ground = state[:, 0], state[:, 1]
        cells = state[:, 2:2 + k]
        hidden = state[:, 2 + k:]
        scale = torch.cat([torch.full((n, 1), c.snow_scale_mm, dtype=state.dtype, device=state.device), laws.capacity[:, :1].expand(-1, k).to(state.dtype), torch.full((n, 1), c.groundwater_storage_ref_mm, dtype=state.dtype, device=state.device)], dim=1)
        rate = laws.groundwater_rate
        fluxes, stores, et_from_ground = [], [], []
        for day in range(precip.shape[0]):
            read = torch.cat([snow[:, None], cells, ground[:, None]], dim=-1) if c.gru_reads_groundwater else torch.cat([snow[:, None], cells], dim=-1)
            level = torch.log1p(torch.clamp(read, min=0.0) / scale[:, :read.shape[1]])
            hidden = self.recurrent_cell(torch.cat([forcing[day], laws.latent, level], dim=-1), hidden)
            g = self.gate_head(hidden)
            f_snow = torch.sigmoid(g[:, 0] - k_snow * t_scaled[day])
            f_melt = torch.sigmoid(g[:, 1] + k_melt * t_scaled[day])
            snowfall = f_snow * precip[day]
            snow = snow + snowfall
            melt = f_melt * snow
            snow = snow - melt
            inflow = precip[day] - snowfall + melt
            spread = torch.softmax(g[:, 2:2 + k], dim=-1)
            redistribution = torch.softmax(g[:, 2 + k:2 + k + k * k].view(n, k, k), dim=-1)  # ligne i : où va l'eau de la cellule i ; somme 1, la masse se conserve
            water = inflow[:, None] * spread + torch.einsum("ni,nij->nj", cells, redistribution)
            leaving = torch.sigmoid(g[:, 2 + k + k * k:2 + 2 * k + k * k]) * water
            cells = water - leaving
            destination = torch.softmax(g[:, 2 + 2 * k + k * k:2 + 5 * k + k * k].view(n, k, 3), dim=-1) * leaving[..., None]  # rivière, évapotranspiration, recharge
            et_wanted = destination[..., 1].sum(-1)
            etr = torch.minimum(et_wanted, etp[day].clamp(min=0.0))
            returned = (et_wanted - etr) / et_wanted.clamp(min=1e-9)
            cells = cells + destination[..., 1] * returned[:, None]  # l'évapotranspiration au-delà de l'ETP reste dans les cellules d'où elle venait
            q_fast = destination[..., 0].sum(-1)
            recharge = destination[..., 2].sum(-1)
            ground = ground + recharge
            taken = torch.minimum(pumping[day], ground)
            ground = ground - taken
            if c.groundwater_et_gate:
                et_ground = torch.minimum(torch.sigmoid(g[:, -1]) * (etp[day].clamp(min=0.0) - etr), ground)  # demande non satisfaite par les cellules, prise à la nappe au plus son eau
                ground = ground - et_ground
                etr = etr + et_ground
                et_from_ground.append(et_ground)
            left = self.groundwater_step(ground, rate)
            base = ground - left
            ground = left
            fluxes.append(torch.stack([q_fast, torch.zeros_like(q_fast), base, etr, recharge, taken, melt, snowfall]))
            if keep_states:
                stores.append(torch.stack([snow, cells.sum(-1), torch.zeros_like(snow), ground], dim=-1))
        stacked = torch.stack(fluxes)
        out = {key: stacked[:, i] for i, key in enumerate(FLUXES)}
        if c.groundwater_et_gate:
            out["etr_groundwater"] = torch.stack(et_from_ground)  # part de l'ETR prise à la nappe, comprise dans `etr`
        if keep_states:
            out["storage"] = torch.stack(stores)
        return out, torch.cat([snow[:, None], ground[:, None], cells, hidden], dim=-1)
