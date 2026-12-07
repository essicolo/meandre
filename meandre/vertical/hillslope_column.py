"""Colonne de sol à nappe déduite du profil, par position sur le versant (plan du 2026-12-07).

Un tronçon porte P positions le long de son versant, de la rivière (indice 0) à la ligne de partage, chacune avec une colonne de sol de la surface à la base du profil. La colonne a deux états, en mm : l'eau de la zone racinaire et l'eau du profil sous les racines.

Sous les racines, le profil de succion est à l'équilibre hydrostatique avec la nappe : à la hauteur y au-dessus de la nappe la succion vaut y, la teneur en eau suit la courbe de rétention de van Genuchten. L'eau du profil est donc une fonction de la profondeur de la nappe (table de `hydrostatic.table`), la nappe est la profondeur où la pression s'annule et la porosité de drainage est la pente de cette table : rien n'est appris pour elle.

Flux, par jour :
- part saturée de la surface : loi de la profondeur de la nappe, exp(-d / e) au départ ; la pluie qui y tombe ruisselle, l'évaporation y est prise au taux potentiel dans le profil ;
- transpiration dans la zone racinaire : ETP fois une réduction selon la succion, 1 / (1 + (psi / psi50)^p) au départ ;
- échange vertical entre la zone racinaire et la nappe par Darcy, q = K (1 - psi_r / (d - z_c)), avec psi_r la succion moyenne des racines, d la profondeur de la nappe, z_c le milieu de la zone racinaire. Vers le bas la conductivité est celle de la zone racinaire, K(theta) : c'est le drainage par gravité quand les racines sont plus humides que l'équilibre, et il ne passe pas par la conductivité, très faible, du profil d'équilibre au-dessus de la nappe (remarque d'Essi, 2026-12-07). Vers le haut c'est la remontée capillaire, à la conductivité d'équilibre de la base des racines. L'échange s'arrête à l'équilibre : il ne peut pas le dépasser en un pas ;
- écoulement latéral de la zone saturée par Darcy, F = T dH / dx (m²/j par mètre de largeur), T la transmissivité sous la nappe (conductivité latérale décroissante avec la profondeur), H la cote de la nappe au-dessus de la rivière sur un versant plan de pente tan(beta). La position 0 se vide dans la rivière, qui ne réalimente pas le versant ;
- prélèvement souterrain pris dans le profil ;
- débordement : l'eau au-delà de la saturation du profil remonte dans les racines, au-delà de la saturation des racines elle ruisselle.

Le flux latéral est traité implicitement par rapport à son stock d'origine (une itération de Newton, dérivée par différence dans la table) : un pas d'un jour reste stable quand le versant se vide en quelques heures.
Unités : états et flux en mm et mm/j, rapportés à la surface de la position ; les sorties sont rapportées à la surface du tronçon.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from meandre.hydrotel.bv3c2 import gauss_legendre
from meandre.vertical import hydrostatic


@dataclass(frozen=True)
class HillslopeConfig:
    stress_psi50_m: float = 150.0  # succion de demi-prélèvement, flétrissement conventionnel (1,5 MPa)
    stress_shape: float = 3.0  # exposant de la loi en S (van Genuchten 1987)
    saturation_depth_scale_m: float = 0.3  # profondeur de nappe à laquelle la part saturée tombe à 1/e
    quadrature_points: int = 6  # points de Gauss-Legendre de l'eau d'équilibre de la zone racinaire
    substeps: int = 1  # sous-pas par jour ; 1 en service, plus pour vérifier la convergence
    derivative_step_mm: float = 0.1  # écart de la différence finie du flux latéral
    lateral_iterations: int = 1  # balayages de la chaîne des positions par pas ; un suffit (mesuré le 2026-12-07 : 2 balayages changent le débit de moins de 0,3 %)
    bisection_steps: int = 30  # pas de bissection des bilans implicites : 1e-6 mm de précision sur un intervalle de 1 000 mm


@dataclass
class HillslopeParams:
    """Tenseurs par tronçon et par position, (n, P), sauf `length_m` et `slope`, (n,). Conductivités en m/j."""
    fraction: Tensor  # part de la surface du tronçon, somme 1, position 0 à la rivière
    length_m: Tensor  # longueur du versant, de la rivière à la ligne de partage
    slope: Tensor  # pente du versant, tan(beta)
    root_depth_m: Tensor
    profile_depth_m: Tensor  # profondeur de la base du profil sous la surface
    thetas: Tensor
    theta_r: Tensor
    alpha: Tensor  # 1/m
    n: Tensor
    ks_vertical: Tensor
    ks_lateral: Tensor
    decay_length_m: Tensor | None = None  # la conductivité latérale décroît en exp(-profondeur / e) sous les racines


@dataclass
class HillslopeState:
    root_water: Tensor  # mm, (n, P)
    profile_water: Tensor  # mm, (n, P)


def _flat(x: Tensor) -> Tensor:
    return x.reshape(-1)


class HillslopeColumn:
    def __init__(self, params: HillslopeParams, config: HillslopeConfig = HillslopeConfig(), saturated_fraction_law=None, stress_law=None):
        self.p, self.c = params, config
        self.saturated_fraction_law = saturated_fraction_law or self._saturated_fraction
        self.stress_law = stress_law or self._stress
        p = params
        self.shape = p.fraction.shape
        self.thickness = p.profile_depth_m - p.root_depth_m
        decay = None if p.decay_length_m is None else _flat(p.decay_length_m)
        tb, tr, _ = hydrostatic.table(_flat(self.thickness), _flat(p.thetas), _flat(p.theta_r), _flat(p.alpha), _flat(p.n), _flat(p.ks_lateral), decay)
        self.theta_bar, self.transmissivity = tb, tr
        self.grid = hydrostatic._water_table_grid(_flat(self.thickness))
        # Transmissivité de toute la colonne, de la surface à la base, selon la hauteur de la nappe : quand la nappe monte dans la zone racinaire, celle-ci conduit aussi.
        _, self.t_full, _ = hydrostatic.table(_flat(p.profile_depth_m), _flat(p.thetas), _flat(p.theta_r), _flat(p.alpha), _flat(p.n), _flat(p.ks_lateral), decay)
        self.grid_full = hydrostatic._water_table_grid(_flat(p.profile_depth_m))
        extent = p.fraction * p.length_m[:, None]
        self.extent = extent
        self.centre = torch.cumsum(extent, 1) - 0.5 * extent
        self.elevation = self.centre * p.slope[:, None]
        self.root_saturated = 1000.0 * p.thetas * p.root_depth_m
        self.root_residual = 1000.0 * p.theta_r * p.root_depth_m
        self.profile_saturated = 1000.0 * p.thetas * self.thickness
        self.profile_dry = 1000.0 * self.theta_bar[:, 0].reshape(self.shape) * self.thickness
        pairs = gauss_legendre(config.quadrature_points)
        self.xq = torch.tensor([x for x, _ in pairs], dtype=p.fraction.dtype, device=p.fraction.device)
        self.wq = torch.tensor([w for _, w in pairs], dtype=p.fraction.dtype, device=p.fraction.device)

    # Lois de départ, remplaçables par un MLP monotone.
    def _saturated_fraction(self, depth: Tensor) -> Tensor:
        return torch.exp(-torch.clamp(depth, min=0.0) / self.c.saturation_depth_scale_m)

    def _stress(self, suction: Tensor) -> Tensor:
        return 1.0 / (1.0 + (torch.clamp(suction, min=0.0) / self.c.stress_psi50_m) ** self.c.stress_shape)

    # Profil sous les racines : profondeur de nappe et transmissivité selon l'eau du profil.
    def _lookup(self, profile_water: Tensor) -> tuple[Tensor, Tensor]:
        theta = _flat(profile_water / (1000.0 * self.thickness))
        g = self.theta_bar.shape[1]
        idx = torch.searchsorted(self.theta_bar.contiguous(), theta.detach()[:, None].contiguous()).squeeze(1).clamp(1, g - 1)
        lo = idx - 1
        t0, t1 = self.theta_bar.gather(1, lo[:, None]).squeeze(1), self.theta_bar.gather(1, idx[:, None]).squeeze(1)
        a = torch.clamp((theta - t0) / torch.clamp(t1 - t0, min=1e-12), 0.0, 1.0)
        pick = lambda v: v.gather(1, lo[:, None]).squeeze(1) * (1.0 - a) + v.gather(1, idx[:, None]).squeeze(1) * a
        height = pick(self.grid).reshape(self.shape)
        return self.p.profile_depth_m - height, pick(self.transmissivity).reshape(self.shape)

    def water_table_depth(self, state: HillslopeState) -> Tensor:
        """Profondeur de la nappe sous la surface (m). Profil saturé : la nappe monte dans la zone racinaire avec son remplissage au-delà de l'équilibre."""
        return self._depth(state.root_water, state.profile_water)

    def _depth(self, root_water: Tensor, profile_water: Tensor) -> Tensor:
        depth, _ = self._lookup(profile_water)
        full = profile_water >= self.profile_saturated - 1e-6
        eq = self._root_equilibrium(self.p.root_depth_m)
        fill = torch.clamp((root_water - eq) / torch.clamp(self.root_saturated - eq, min=1e-6), 0.0, 1.0)
        return torch.where(full, self.p.root_depth_m * (1.0 - fill), depth)

    def _full_transmissivity(self, depth: Tensor) -> Tensor:
        """Transmissivité de la colonne entière (m²/j) pour une nappe à la profondeur `depth`, interpolée sur la hauteur de la nappe au-dessus de la base."""
        height = _flat(self.p.profile_depth_m - depth)
        g = self.grid_full
        idx = torch.searchsorted(g.contiguous(), height.detach()[:, None].contiguous()).squeeze(1).clamp(1, g.shape[1] - 1)
        lo = idx - 1
        g0, g1 = g.gather(1, lo[:, None]).squeeze(1), g.gather(1, idx[:, None]).squeeze(1)
        a = torch.clamp((height - g0) / torch.clamp(g1 - g0, min=1e-12), 0.0, 1.0)
        t = self.t_full.gather(1, lo[:, None]).squeeze(1) * (1.0 - a) + self.t_full.gather(1, idx[:, None]).squeeze(1) * a
        return t.reshape(self.shape)

    def _root_equilibrium(self, depth: Tensor) -> Tensor:
        """Eau de la zone racinaire à l'équilibre hydrostatique avec une nappe à la profondeur `depth` (mm)."""
        zr = self.p.root_depth_m
        z = 0.5 * zr[..., None] * (self.xq + 1.0)
        suction = torch.clamp(depth[..., None] - z, min=0.0)
        e = lambda v: v[..., None]
        theta = hydrostatic._vg_theta(suction, e(self.p.thetas), e(self.p.theta_r), e(self.p.alpha), e(self.p.n))
        return 1000.0 * 0.5 * zr * (theta * self.wq).sum(-1)

    def _root_suction(self, root_water: Tensor) -> Tensor:
        p = self.p
        se = torch.clamp((root_water - self.root_residual) / (self.root_saturated - self.root_residual), 1e-6, 1.0)
        m = 1.0 - 1.0 / p.n
        return torch.clamp(se ** (-1.0 / m) - 1.0, min=1e-12) ** (1.0 / p.n) / p.alpha

    def _lateral(self, root_water: Tensor, profile_water: Tensor) -> Tensor:
        """Flux latéral sortant de chaque position vers l'aval (m²/j par mètre de largeur), positif vers la rivière ; la position 0 se vide dans la rivière."""
        depth = self._depth(root_water, profile_water)
        t = self._full_transmissivity(depth)
        head = self.elevation - depth
        down_head = torch.cat([torch.zeros_like(head[:, :1]), head[:, :-1]], 1)
        dx = torch.cat([self.centre[:, :1], self.centre[:, 1:] - self.centre[:, :-1]], 1)
        return t * torch.clamp(head - down_head, min=0.0) / dx

    def _joint_equilibrium_transfer(self, root: Tensor, profile: Tensor) -> Tensor:
        """Transfert x (mm, positif vers le bas) qui met la zone racinaire à l'équilibre hydrostatique avec la nappe qu'il produit : g(x) = racines − x − équilibre(nappe(racines − x, profil + x)) = 0. g décroît avec x, la bissection converge toujours ; une étape de Newton différentiable au point trouvé rend le gradient."""
        lower = -torch.clamp(profile - self.profile_dry, min=0.0)
        upper = torch.clamp(root - self.root_residual, min=0.0)

        def g(x):
            return root - x - self._root_equilibrium(self._depth(root - x, profile + x))

        with torch.no_grad():
            lo, hi = lower.detach().clone(), upper.detach().clone()
            for _ in range(self.c.bisection_steps):
                mid = 0.5 * (lo + hi)
                positive = g(mid) > 0.0
                lo = torch.where(positive, mid, lo)
                hi = torch.where(positive, hi, mid)
            x = 0.5 * (lo + hi)
            d = self.c.derivative_step_mm
            slope = torch.clamp(-(g(x + d) - g(x - d)) / (2.0 * d), min=1.0)
        return torch.minimum(torch.maximum(x + g(x) / slope, lower), upper)

    def _lateral_step(self, root: Tensor, profile: Tensor, dt: float) -> tuple[Tensor, Tensor]:
        """Écoulement latéral d'un pas, implicite sur toute la chaîne des positions. Chaque position fait son bilan F(S') = S' − S − apport amont + dt r(S') = 0, avec r la sortie vers l'aval (mm/j), la cote de la nappe en aval prise à l'estimation courante de fin de pas ; le balayage va de la ligne de partage vers la rivière et se répète `lateral_iterations` fois. F croît avec S', donc la bissection converge toujours, y compris au coude de la saturation, où la porosité de drainage de la frange capillaire tend vers zéro et où Newton oscillait d'un jour à l'autre. La bissection se fait hors gradient ; une dernière étape de Newton différentiable au point trouvé rend le gradient du théorème des fonctions implicites. Rend le profil de fin de pas et le débit vers la rivière (mm/j rapporté au tronçon)."""
        delta = self.c.derivative_step_mm
        n_pos = profile.shape[1]
        dx = torch.cat([self.centre[:, :1], self.centre[:, 1:] - self.centre[:, :-1]], 1)
        put = lambda x, k, v: torch.cat([x[:, :k], v[:, None], x[:, k + 1:]], 1)
        estimate = profile
        volume0 = None
        for _ in range(self.c.lateral_iterations):
            head_est = self.elevation - self._depth(root, estimate)
            cols = list(estimate.unbind(1))
            inflow = torch.zeros_like(profile[:, 0])
            for k in range(n_pos - 1, -1, -1):
                s = profile[:, k]

                def residual(value, k=k, s=s, inflow=inflow):
                    depth = self._depth(root, put(estimate, k, value))
                    t = self._full_transmissivity(depth)[:, k]
                    down = head_est[:, k - 1] if k > 0 else torch.zeros_like(value)
                    r = 1000.0 * t * torch.clamp(self.elevation[:, k] - depth[:, k] - down, min=0.0) / dx[:, k] / self.extent[:, k]
                    return value - s - inflow + dt * r

                upper = s + inflow
                lower = torch.minimum(upper, self.profile_dry[:, k])
                with torch.no_grad():
                    lo, hi = lower.detach().clone(), upper.detach().clone()
                    for _ in range(self.c.bisection_steps):
                        mid = 0.5 * (lo + hi)
                        positive = residual(mid) > 0.0
                        hi = torch.where(positive, mid, hi)
                        lo = torch.where(positive, lo, mid)
                    root_value = 0.5 * (lo + hi)
                    slope = 1.0 + torch.clamp((residual(root_value + delta) - residual(root_value - delta)) / (2.0 * delta) - 1.0, min=0.0)
                value = root_value - residual(root_value) / slope
                value = torch.minimum(torch.maximum(value, lower), upper)
                leaving = upper - value
                cols[k] = value
                volume = leaving * self.extent[:, k]
                if k > 0:
                    inflow = volume / self.extent[:, k - 1]
                else:
                    volume0 = volume
            estimate = torch.stack(cols, 1)
        return estimate, volume0 / self.p.length_m

    def initial_state(self, depth_m: Tensor) -> HillslopeState:
        """État à l'équilibre hydrostatique pour une nappe à la profondeur donnée, (n, P)."""
        height = self.p.profile_depth_m - depth_m
        g = self.grid
        hf = _flat(height)
        idx = torch.searchsorted(g.contiguous(), hf[:, None].contiguous()).squeeze(1).clamp(1, g.shape[1] - 1)
        lo = idx - 1
        g0, g1 = g.gather(1, lo[:, None]).squeeze(1), g.gather(1, idx[:, None]).squeeze(1)
        a = torch.clamp((hf - g0) / torch.clamp(g1 - g0, min=1e-12), 0.0, 1.0)
        theta = self.theta_bar.gather(1, lo[:, None]).squeeze(1) * (1.0 - a) + self.theta_bar.gather(1, idx[:, None]).squeeze(1) * a
        return HillslopeState(root_water=self._root_equilibrium(depth_m), profile_water=1000.0 * theta.reshape(self.shape) * self.thickness)

    def total_water(self, state: HillslopeState) -> Tensor:
        """Eau du sol du tronçon (mm), pondérée par la part de chaque position."""
        return ((state.root_water + state.profile_water) * self.p.fraction).sum(1)

    def step(self, state: HillslopeState, apport: Tensor, etp: Tensor, pumping: Tensor | None = None) -> tuple[HillslopeState, dict]:
        """Un jour. `apport`, `etp`, `pumping` en mm/j par tronçon, (n,)."""
        out = None
        dt = 1.0 / self.c.substeps
        for _ in range(self.c.substeps):
            state, o = self._substep(state, apport, etp, pumping, dt)
            out = o if out is None else {k: out[k] + o[k] for k in o}
        return state, out

    def _substep(self, state: HillslopeState, apport: Tensor, etp: Tensor, pumping: Tensor | None, dt: float) -> tuple[HillslopeState, dict]:
        p = self.p
        root, profile = state.root_water, state.profile_water
        rain, demand = apport[:, None] * dt, etp[:, None] * dt
        depth = self.water_table_depth(state)
        # Surface : la part saturée ruisselle et évapore au taux potentiel dans le profil.
        saturated = torch.clamp(self.saturated_fraction_law(depth), 0.0, 1.0)
        runoff = rain * saturated
        root = root + rain - runoff
        evaporation = torch.minimum(demand * saturated, torch.clamp(profile - self.profile_dry, min=0.0))
        profile = profile - evaporation
        # Transpiration selon la succion des racines.
        suction = self._root_suction(root)
        transpiration = torch.minimum(demand * (1.0 - saturated) * self.stress_law(suction), torch.clamp(root - self.root_residual, min=0.0))
        root = root - transpiration
        # Échange vertical de Darcy, arrêté à l'équilibre commun des deux stocks : le transfert x vers le bas qui donne racines − x = équilibre(nappe(profil + x)). Arrêté à l'équilibre du début du pas, il le dépassait, parce que dans la frange capillaire 1 mm déplace la nappe de plusieurs centimètres, et oscillait d'un jour à l'autre.
        depth = self._depth(root, profile)
        suction = self._root_suction(root)
        target = self._joint_equilibrium_transfer(root, profile)
        gap = torch.clamp(depth - 0.5 * p.root_depth_m, min=0.05)
        gradient = 1.0 - suction / gap
        k_down = hydrostatic._vg_k(suction, p.ks_vertical, p.alpha, p.n)
        k_up = hydrostatic._vg_k(torch.clamp(depth - p.root_depth_m, min=0.0), p.ks_vertical, p.alpha, p.n)
        down = torch.minimum(1000.0 * dt * k_down * torch.clamp(gradient, min=0.0), torch.clamp(target, min=0.0))
        up = torch.minimum(1000.0 * dt * k_up * torch.clamp(-gradient, min=0.0), torch.clamp(-target, min=0.0))
        root = root - down + up
        profile = profile + down - up
        profile, baseflow = self._lateral_step(root, profile, dt)
        # Prélèvement souterrain, réparti selon l'eau disponible de chaque position.
        taken = torch.zeros_like(baseflow)
        if pumping is not None:
            available = torch.clamp(profile - self.profile_dry, min=0.0)
            total = (available * p.fraction).sum(1)
            taken = torch.minimum(pumping * dt, total)
            profile = profile - available * (taken / torch.clamp(total, min=1e-9))[:, None]
        # Débordements : du profil vers les racines, des racines vers la surface.
        excess = torch.clamp(profile - self.profile_saturated, min=0.0)
        profile, root = profile - excess, root + excess
        spill = torch.clamp(root - self.root_saturated, min=0.0)
        root = root - spill
        w = p.fraction
        out = {"q_surface": ((runoff + spill) * w).sum(1), "q_base": baseflow, "etr": ((transpiration + evaporation) * w).sum(1), "recharge": ((down - up) * w).sum(1), "pumping_taken": taken, "saturated_fraction": (saturated * w).sum(1) * dt}
        return HillslopeState(root_water=root, profile_water=profile), out

    def run(self, state: HillslopeState, apport: Tensor, etp: Tensor, pumping: Tensor | None = None, keep_depth: bool = False) -> tuple[HillslopeState, dict]:
        """Série de jours. `apport` et `etp` en (T, n). Rend les flux en (T, n) et, sur demande, la profondeur de nappe en (T, n, P)."""
        series: dict = {}
        depths = []
        for t in range(apport.shape[0]):
            state, o = self.step(state, apport[t], etp[t], None if pumping is None else pumping[t])
            for k, v in o.items():
                series.setdefault(k, []).append(v)
            if keep_depth:
                depths.append(self.water_table_depth(state))
        out = {k: torch.stack(v) for k, v in series.items()}
        if keep_depth:
            out["water_table_depth"] = torch.stack(depths)
        return state, out


def uniform_params(n_reaches: int, positions: tuple[float, ...], dtype=torch.float64, **values) -> HillslopeParams:
    """Paramètres uniformes pour les bancs : `positions` donne les parts de surface de la rivière à la ligne de partage, `values` une valeur par champ."""
    f = torch.tensor(positions, dtype=dtype)[None, :].expand(n_reaches, -1).clone()
    full = lambda v: torch.full_like(f, float(v))
    args = {}
    for field in fields(HillslopeParams):
        if field.name == "fraction":
            args[field.name] = f
        elif field.name in ("length_m", "slope"):
            args[field.name] = torch.full((n_reaches,), float(values[field.name]), dtype=dtype)
        elif field.name == "decay_length_m" and values.get(field.name) is None:
            args[field.name] = None
        else:
            args[field.name] = full(values[field.name])
    return HillslopeParams(**args)
