"""Colonne de sol à nappe déduite du profil, par position sur le versant (plan du 2026-12-07).

Un tronçon porte P positions le long de son versant, de la rivière (indice 0) à la ligne de partage, chacune avec une colonne de sol de la surface à la base du profil. La colonne a deux états, en mm : l'eau de la zone racinaire et l'eau du profil sous les racines.

Sous les racines, le profil de succion est à l'équilibre hydrostatique avec la nappe : à la hauteur y au-dessus de la nappe la succion vaut y, la teneur en eau suit la courbe de rétention de van Genuchten. L'eau du profil est donc une fonction de la profondeur de la nappe, la nappe est la profondeur où la pression s'annule et la porosité de drainage est la pente de cette fonction : rien n'est appris pour elle. Quand le profil est saturé, la nappe monte dans la zone racinaire selon l'eau de celle-ci, par la même courbe d'équilibre.

Flux, par jour :
- part saturée de la surface : loi de la profondeur de la nappe, exp(-d / e) au départ ; la pluie qui y tombe ruisselle, l'évaporation y est prise au taux potentiel dans le profil ;
- transpiration dans la zone racinaire : ETP fois une réduction selon la succion, 1 / (1 + (psi / psi50)^p) au départ ;
- échange vertical entre la zone racinaire et la nappe par Darcy, q = K (1 - psi_r / (d - z_c)), psi_r la succion moyenne des racines, d la profondeur de la nappe, z_c le milieu de la zone racinaire. Vers le bas, K est la conductivité de la zone racinaire, matrice de van Genuchten plus macropores, K_mac exp(-psi_r / psi_mac) (Jarvis 1994) : les puits en nappe libre remontent un jour après la pluie, alors que la matrice seule mettrait des centaines de jours à drainer un mètre de loam (mesuré le 2026-12-07). Le drainage ne passe donc pas par la conductivité, très faible, du profil d'équilibre au-dessus de la nappe (remarque d'Essi, 2026-12-07). Vers le haut c'est la remontée capillaire, à la conductivité de la matrice à la base des racines. L'échange s'arrête à l'équilibre commun des deux stocks, où l'eau totale égale l'eau d'équilibre de la nappe qu'elle produit ;
- écoulement latéral de la zone saturée par Darcy, F = T dH / dx (m²/j par mètre de largeur), T la transmissivité de toute la colonne sous la nappe et dans la frange (conductivité latérale décroissante avec la profondeur), H la cote de la nappe sur un versant plan de pente tan(beta), le sol de la berge à la cote 0. La position 0 se vide dans la rivière, dont la surface est à la profondeur du chenal sous la berge (`channel_depth_m`), et qui ne réalimente pas le versant ;
- prélèvement souterrain pris dans le profil ;
- débordement : l'eau au-delà de la saturation du profil remonte dans les racines, au-delà de la saturation des racines elle ruisselle.

Sol de surface, optionnel : la zone racinaire peut porter sa propre rétention et sa conductivité de matrice (`root_*`), distinctes de celles du profil sous elle, par exemple un loam sur un till dense. Absentes, la colonne n'a qu'un matériau.

Roc fracturé, optionnel : sous la base du dépôt, une couche d'épaisseur `rock_thickness_m`, de porosité de fracture `rock_porosity` et de conductivité `rock_ks` uniformes. Les fractures se vident à succion quasi nulle : l'eau du roc est la porosité fois l'épaisseur saturée, sans frange, et sa transmissivité la conductivité fois cette épaisseur. Sans roc, la base du dépôt est imperméable et un sol mince se vide jusqu'au roc en été, ce qui arrête le débit de base (mesuré le 2026-12-07 sur 169 bassins : un tiers des étiages d'été simulés sous 5 % de l'observé). Les essais de puits des PACES donnent au roc des trente à soixante premiers mètres des conductivités médianes de 2e-7 à 1,5e-5 m/s.

Résolution. Toutes les relations d'équilibre sont tabulées une fois par simulation sur une grille de profondeurs de nappe propre à chaque colonne : eau du profil, eau d'équilibre des racines, transmissivité. Le bilan implicite de l'écoulement latéral, S' + dt r(S') = S + apport amont, et l'équilibre commun de l'échange vertical se résolvent en évaluant la fonction sur toute la grille et en interpolant au changement de signe : pas d'itération, et la solution reste différentiable par l'interpolation. Les fonctions étant monotones, le changement de signe est unique ; le coude de la saturation, où la porosité de drainage de la frange tend vers zéro, ne fait plus osciller le pas d'un jour.
Unités : états et flux en mm et mm/j, rapportés à la surface de la position ; les sorties sont rapportées à la surface du tronçon.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from meandre.hydrotel.bv3c2 import gauss_legendre
from meandre.vertical import hydrostatic, steady_profile


# Hauteurs au-dessus de la base du profil ajoutées à la grille de la zone saturée de Boussinesq, m (résolution numérique).
AQUIFER_BASE_HEIGHTS_M = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35)


@dataclass(frozen=True)
class HillslopeConfig:
    stress_psi50_m: float = 150.0  # succion de demi-prélèvement, flétrissement conventionnel (1,5 MPa)
    stress_shape: float = 3.0  # exposant de la loi en S (van Genuchten 1987)
    saturation_depth_scale_m: float = 0.3  # profondeur de nappe à laquelle la part saturée tombe à 1/e
    macropore_suction_m: float = 0.3  # succion à laquelle la conductivité des macropores tombe à 1/e
    quadrature_points: int = 6  # points de Gauss-Legendre de l'eau d'équilibre de la zone racinaire
    aquifer_newton_steps: int = 8  # itérations de Newton du pas latéral de la zone saturée quand la conductivité décroît avec la profondeur
    root_zone_points: int = 8  # points de la grille des profondeurs de nappe dans la zone racinaire
    substeps: int = 1  # sous-pas par jour ; 1 en service, plus pour vérifier la convergence
    lateral_scheme: str = "sweep"  # zone saturée de Boussinesq : "sweep", balayage de la crête à la rivière, charge aval prise au début du pas (ne converge pas avec le nombre de positions au pas d'un jour, banc du 2026-12-08) ; "implicit", toutes les positions résolues ensemble
    implicit_newton_steps: int = 20  # itérations de Newton du pas implicite
    implicit_active_passes: int = 3  # passes de l'ensemble actif des positions pleines du pas implicite
    implicit_tolerance_m: float = 1e-9  # arrêt de Newton quand la plus grande correction de l'épaisseur saturée passe sous ce seuil, m
    steady_flux_profile: bool = False  # profil de Kisch sous le flux du profil au lieu de l'équilibre hydrostatique ; faux, la colonne d'origine au bit près
    flux_grid_mm: tuple[float, ...] = (0.0, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # flux de la table du profil de Kisch, mm/j ; interpolation en log(1 + q / q1), q1 le premier flux non nul
    surface_runoff_exponent: float = 8.0  # horizon de surface mince : part (s / s_sat)^b de la pluie qui ruisselle, s l'eau de l'horizon (aire contributive variable de la colonne d'Hydrotel du modèle du 24 novembre, b = 8 dans sa recette)
    surface_increments: int = 24  # incréments de la pluie du jour dans l'horizon de surface, qui se remplit pendant l'orage ; la pluie est répartie uniformément sur le jour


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
    ks_vertical: Tensor  # conductivité à saturation de la matrice
    ks_lateral: Tensor
    decay_length_m: Tensor | None = None  # la conductivité latérale décroît en exp(-profondeur / e)
    ks_macropore: Tensor | None = None  # conductivité verticale des macropores, active près de la saturation
    rock_thickness_m: Tensor | None = None  # épaisseur du roc fracturé sous la base du dépôt ; absent, base imperméable
    rock_porosity: Tensor | None = None  # porosité des fractures, qui se vident à succion quasi nulle
    rock_ks: Tensor | None = None  # conductivité du roc fracturé, m/j
    drainable_porosity: Tensor | None = None  # zone saturée de Boussinesq sous les racines : porosité de drainage effective du versant ; la transmissivité est alors ks_lateral fois l'épaisseur saturée ; absente, tables de van Genuchten
    ks_shallow: Tensor | None = None  # zone saturée de Boussinesq : conductivité latérale supplémentaire du sol perméable sous les racines, qui décroît en exp(-(d - z_r) / shallow_decay_m) avec la profondeur d ; la transmissivité croît alors plus vite que l'épaisseur saturée quand la nappe monte (rétroaction de transmissivité, Bishop et al. 2004). Absente, conductivité uniforme ks_lateral
    shallow_decay_m: Tensor | None = None  # longueur de décroissance de ks_shallow sous la base des racines
    root_thetas: Tensor | None = None  # rétention et conductivité propres à la zone racinaire (sol de surface) ; absentes, celles du profil
    root_theta_r: Tensor | None = None
    root_alpha: Tensor | None = None
    root_n: Tensor | None = None
    root_ks_vertical: Tensor | None = None
    width: Tensor | None = None  # zone saturée de Boussinesq : largeur relative de chaque position, sans unité ; la position k occupe la longueur L (f_k / w_k) / somme(f_j / w_j) et sa face aval a la largeur w_k, si bien qu'un bas de versant étroit reçoit l'eau de tout le versant (versant convergent, Troch et al. 2003). Absente, versant plan de largeur uniforme
    elevation_m: Tensor | None = None  # (n, P) cote du sol de chaque position au-dessus du niveau de la rivière, par exemple la hauteur moyenne au-dessus du cours d'eau de sa classe de distance (HAND, Nobre et al. 2011) ; absente, plan incliné de pente `slope`
    channel_depth_m: Tensor | None = None  # (n,) profondeur du chenal à pleins bords : la surface de l'eau de la rivière est à cette profondeur sous le sol de la berge ; absent, au niveau du sol
    surface_depth_m: Tensor | None = None  # (n, P) épaisseur d'un horizon de surface mince au-dessus de la zone racinaire, du matériau de la zone racinaire : la pluie hors part saturée y entre, une part (s / s_sat)^b ruisselle, le reste se draine vers les racines par gravité (Darcy, conductivité de van Genuchten) et s'évapore ; absente, toute la pluie entre dans les racines


@dataclass
class HillslopeState:
    root_water: Tensor  # mm, (n, P)
    profile_water: Tensor  # mm, (n, P)
    profile_flux: Tensor | None = None  # mm/j, (n, P) : flux qui fixe la forme du profil de Kisch ; absent sans `steady_flux_profile`
    surface_water: Tensor | None = None  # mm, (n, P) : eau de l'horizon de surface mince ; absent sans `surface_depth_m`


def _flat(x: Tensor) -> Tensor:
    return x.reshape(-1)


def _interp(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """Interpolation linéaire ligne par ligne : x (N,) dans xp (N, G) croissant, valeurs fp (N, G) ; bornée aux extrémités."""
    g = xp.shape[1]
    idx = torch.searchsorted(xp.detach().contiguous(), x.detach()[:, None].contiguous()).squeeze(1).clamp(1, g - 1)
    lo = idx - 1
    x0, x1 = xp.gather(1, lo[:, None]).squeeze(1), xp.gather(1, idx[:, None]).squeeze(1)
    a = torch.clamp((x - x0) / torch.clamp(x1 - x0, min=1e-12), 0.0, 1.0)
    return fp.gather(1, lo[:, None]).squeeze(1) * (1.0 - a) + fp.gather(1, idx[:, None]).squeeze(1) * a


def _root_of_decreasing(f: Tensor, d: Tensor) -> Tensor:
    """Zéro, par ligne, d'une fonction décroissante échantillonnée f (N, G) sur la grille d (N, G) croissante ; interpolation linéaire au changement de signe, bornée aux extrémités."""
    g = f.shape[1]
    positive = (f.detach() >= 0.0).sum(1)
    hi = positive.clamp(1, g - 1)
    lo = hi - 1
    f0, f1 = f.gather(1, lo[:, None]).squeeze(1), f.gather(1, hi[:, None]).squeeze(1)
    d0, d1 = d.gather(1, lo[:, None]).squeeze(1), d.gather(1, hi[:, None]).squeeze(1)
    a = torch.clamp(f0 / torch.clamp(f0 - f1, min=1e-12), 0.0, 1.0)
    return d0 + a * (d1 - d0)


class HillslopeColumn:
    def __init__(self, params: HillslopeParams, config: HillslopeConfig = HillslopeConfig(), saturated_fraction_law=None, stress_law=None):
        self.p, self.c = params, config
        self.saturated_fraction_law = saturated_fraction_law or self._saturated_fraction
        self.stress_law = stress_law or self._stress
        p = params
        # Matériau de la zone racinaire : le sien s'il est donné, sinon celui du profil.
        own = lambda v, default: default if v is None else v
        self.root_material = (own(p.root_thetas, p.thetas), own(p.root_theta_r, p.theta_r), own(p.root_alpha, p.alpha), own(p.root_n, p.n), own(p.root_ks_vertical, p.ks_vertical))
        self.shape = p.fraction.shape
        dtype, device = p.fraction.dtype, p.fraction.device
        pairs = gauss_legendre(config.quadrature_points)
        self.xq = torch.tensor([x for x, _ in pairs], dtype=dtype, device=device)
        self.wq = torch.tensor([w for _, w in pairs], dtype=dtype, device=device)
        self.thickness = p.profile_depth_m - p.root_depth_m
        decay = None if p.decay_length_m is None else _flat(p.decay_length_m)
        # Eau du profil sous les racines selon la hauteur de la nappe au-dessus de sa base.
        theta_bar, _, _ = hydrostatic.table(_flat(self.thickness), _flat(p.thetas), _flat(p.theta_r), _flat(p.alpha), _flat(p.n), _flat(p.ks_lateral), decay)
        heights = hydrostatic._water_table_grid(_flat(self.thickness))
        # Transmissivité de toute la colonne selon la hauteur de la nappe au-dessus de la base du profil.
        _, t_full, _ = hydrostatic.table(_flat(p.profile_depth_m), _flat(p.thetas), _flat(p.theta_r), _flat(p.alpha), _flat(p.n), _flat(p.ks_lateral), decay)
        heights_full = hydrostatic._water_table_grid(_flat(p.profile_depth_m))
        # Grille des profondeurs de nappe, croissante : dans la zone racinaire, puis sous elle jusqu'à 100 m sous la base du profil.
        zr = _flat(p.root_depth_m)
        u = torch.linspace(0.0, 1.0, config.root_zone_points + 1, dtype=dtype, device=device)[:-1]
        below = _flat(p.profile_depth_m)[:, None] - heights.flip(1)
        self.depth_grid = torch.cat([u[None, :] * zr[:, None], below], 1)
        thickness = _flat(self.thickness)
        sat_profile = 1000.0 * _flat(p.thetas) * thickness
        self.profile_eq = torch.cat([sat_profile[:, None].expand(-1, config.root_zone_points), 1000.0 * theta_bar.flip(1) * thickness[:, None]], 1)
        self.root_eq = self._root_equilibrium_flat(self.depth_grid)
        self.total_eq = self.profile_eq + self.root_eq
        self.t_grid = _interp_rows(_flat(p.profile_depth_m)[:, None] - self.depth_grid, heights_full, t_full)
        if p.width is None:
            extent = p.fraction * p.length_m[:, None]
            self.face_area = extent
        else:
            assert p.drainable_porosity is not None, "largeur variable : zone saturée de Boussinesq seulement"
            span = p.fraction / p.width
            extent = p.length_m[:, None] * span / span.sum(1, keepdim=True)
            self.face_area = p.width * extent  # surface de la position par unité de largeur de référence
        self.extent = extent
        self.centre = torch.cumsum(extent, 1) - 0.5 * extent
        self.dx = torch.cat([self.centre[:, :1], self.centre[:, 1:] - self.centre[:, :-1]], 1)
        self.elevation = self.centre * p.slope[:, None] if p.elevation_m is None else p.elevation_m
        self.root_saturated = 1000.0 * self.root_material[0] * p.root_depth_m
        self.root_residual = 1000.0 * self.root_material[1] * p.root_depth_m
        self.profile_saturated = sat_profile.reshape(self.shape)
        self.profile_dry = self.profile_eq[:, -1].reshape(self.shape)
        self.root_eq_at_base = self.root_eq[:, config.root_zone_points].reshape(self.shape)
        if p.surface_depth_m is not None:
            self.surface_saturated = 1000.0 * self.root_material[0] * p.surface_depth_m
            self.surface_residual = 1000.0 * self.root_material[1] * p.surface_depth_m
        if p.drainable_porosity is not None:
            assert not config.steady_flux_profile, "profil de Kisch et zone saturée de Boussinesq sont exclusifs"
            self._effective_aquifer()
        if p.rock_thickness_m is not None:
            self._add_rock()
        if config.steady_flux_profile:
            self._add_flux_tables()

    def _effective_aquifer(self) -> None:
        """Zone saturée de Boussinesq sous les racines : l'eau du profil est la part retenue, (θ_s − φ) sur toute l'épaisseur, plus φ fois l'épaisseur saturée ; la transmissivité est K fois l'épaisseur saturée au-dessus de la base du profil, si bien que le débit d'un versant croît comme le carré de la charge (Dupuit-Boussinesq). Les deux grandeurs sont des propriétés effectives du versant, mesurables sur les récessions et dans les puits, et non des courbes de laboratoire."""
        p = self.p
        zr, base = _flat(p.root_depth_m), _flat(p.profile_depth_m)
        phi, thetas = _flat(p.drainable_porosity), _flat(p.thetas)
        # Points serrés juste au-dessus de la base : le débit y croît comme le carré de l'épaisseur saturée, qu'une grille lâche surestime et vide à zéro.
        k = self.c.root_zone_points
        heights = torch.tensor(AQUIFER_BASE_HEIGHTS_M, dtype=base.dtype, device=base.device)
        extra = base[:, None] - heights[None, :]
        assert bool((extra > zr[:, None]).all()), "points du fond de l'aquifère dans la zone racinaire"
        d, order = torch.sort(torch.cat([self.depth_grid, extra], 1), dim=1)
        assert bool((order[:, :k + 1] == torch.arange(k + 1, device=order.device)).all())
        self.depth_grid = d
        self.root_eq = self._root_equilibrium_flat(d)
        self.root_eq_at_base = self.root_eq[:, k].reshape(self.shape)
        saturated = torch.clamp(base[:, None] - torch.maximum(d, zr[:, None]), min=0.0)
        self.profile_eq = 1000.0 * ((thetas - phi) * (base - zr))[:, None] + 1000.0 * phi[:, None] * saturated
        self.total_eq = self.profile_eq + self.root_eq
        self.t_grid = _flat(p.ks_lateral)[:, None] * torch.clamp(base[:, None] - d, min=0.0)
        if p.ks_shallow is not None:
            m, ks = _flat(p.shallow_decay_m)[:, None], _flat(p.ks_shallow)[:, None]
            top = torch.exp(-torch.clamp(d - zr[:, None], min=0.0) / m)
            bottom = torch.exp(-(base - zr)[:, None] / m)
            self.t_grid = self.t_grid + ks * m * torch.clamp(top - bottom, min=0.0)
        self.profile_saturated = self.profile_eq[:, k].reshape(self.shape)
        self.profile_dry = self.profile_eq[:, -1].reshape(self.shape)

    def _add_flux_tables(self) -> None:
        """Tables du profil permanent de Kisch sur la grille des profondeurs, pour chaque flux de `flux_grid_mm` : eau du profil, (N, F, G), et teneur en eau au sommet de la zone non saturée, sous les racines. Conductivité de la matrice seule : l'eau des macropores contourne la matrice sans la mouiller."""
        p = self.p
        zr, base, thetas = _flat(p.root_depth_m), _flat(p.profile_depth_m), _flat(p.thetas)
        d = self.depth_grid
        g = d.shape[1]
        top = torch.clamp(d - zr[:, None], min=0.0)
        bottom = torch.clamp(d - base[:, None], min=0.0)
        grid_mm = torch.tensor(self.c.flux_grid_mm, dtype=d.dtype, device=d.device)
        self.flux_q1 = float(min(q for q in self.c.flux_grid_mm if q > 0.0))
        self.flux_u = torch.log1p(grid_mm / self.flux_q1)
        flux = (grid_mm / 1000.0)[None, :].expand(d.shape[0], -1)
        water, suction = steady_profile.van_genuchten_profile(torch.cat([top, bottom], 1), flux, thetas, _flat(p.theta_r), _flat(p.alpha), _flat(p.n), _flat(p.ks_vertical))
        saturated = thetas[:, None, None] * torch.clamp(base[:, None] - torch.maximum(d, zr[:, None]), min=0.0)[:, None, :]
        eq = 1000.0 * (saturated + water[..., :g] - water[..., g:])
        if p.rock_thickness_m is not None:
            rock = torch.clamp(base[:, None] + _flat(p.rock_thickness_m)[:, None] - torch.maximum(d, base[:, None]), min=0.0)
            eq = eq + 1000.0 * _flat(p.rock_porosity)[:, None, None] * rock[:, None, :]
        e = lambda v: v[:, None, None]
        self.profile_eq_flux = eq
        self.top_theta_flux = hydrostatic._vg_theta(suction[..., :g], e(thetas), e(_flat(p.theta_r)), e(_flat(p.alpha)), e(_flat(p.n)))

    def _pick_flux(self, table: Tensor, flux_mm: Tensor) -> Tensor:
        """Table (N, F, G) interpolée au flux `flux_mm` (N,), en log(1 + q / q1), bornée à la grille."""
        f = table.shape[1]
        u = torch.log1p(torch.clamp(flux_mm, min=0.0) / self.flux_q1)
        hi = torch.searchsorted(self.flux_u.contiguous(), u.detach().contiguous()).clamp(1, f - 1)
        lo = hi - 1
        a = torch.clamp((u - self.flux_u[lo]) / (self.flux_u[hi] - self.flux_u[lo]), 0.0, 1.0)
        take = lambda i: table.gather(1, i[:, None, None].expand(-1, 1, table.shape[2])).squeeze(1)
        return take(lo) * (1.0 - a[:, None]) + take(hi) * a[:, None]

    def _use_flux(self, state: HillslopeState) -> None:
        """Pose les tables du pas courant à la forme du profil de Kisch du flux de l'état."""
        if not self.c.steady_flux_profile:
            return
        self.profile_eq = self._pick_flux(self.profile_eq_flux, _flat(state.profile_flux))
        self.total_eq = self.profile_eq + self.root_eq
        self.profile_dry = self.profile_eq[:, -1].reshape(self.shape)

    def _relax_flux(self, profile_flux: Tensor, exchange: Tensor, depth: Tensor, dt: float) -> Tensor:
        """Le flux du profil suit le flux d'échange de la matrice au rythme d'une onde cinématique qui traverse la zone non saturée : célérité de choc (q_e − q_p) / (θ(q_e) − θ(q_p)), θ au sommet de la zone non saturée pour la nappe courante, temps de parcours = épaisseur / célérité. Flux négatifs ramenés à zéro : la table ne porte pas encore la remontée."""
        q_p, q_e = _flat(profile_flux), torch.clamp(_flat(exchange), min=0.0)
        d = _flat(depth)
        theta_p = _interp(d, self.depth_grid, self._pick_flux(self.top_theta_flux, q_p))
        theta_e = _interp(d, self.depth_grid, self._pick_flux(self.top_theta_flux, q_e))
        dq, dtheta = q_e - q_p, theta_e - theta_p
        thickness = 1000.0 * torch.clamp(d - _flat(self.p.root_depth_m), min=0.0)
        moving = (dtheta.abs() > 1e-9) & (thickness > 0.0)
        celerity = torch.clamp(dq / torch.where(moving, dtheta, torch.ones_like(dtheta)), min=0.0)
        rate = torch.where(moving, -torch.expm1(-dt * celerity / torch.where(moving, thickness, torch.ones_like(thickness))), torch.ones_like(dq))
        return (q_p + rate * dq).reshape(self.shape)

    def _add_rock(self) -> None:
        """Ajoute le roc fracturé aux tables : points de grille dans le roc, eau et transmissivité du roc ajoutées à celles du dépôt."""
        p = self.p
        base, rock = _flat(p.profile_depth_m), _flat(p.rock_thickness_m)
        u = torch.linspace(0.0, 1.0, 9, dtype=base.dtype, device=base.device)[1:]
        extra = base[:, None] + rock[:, None] * u[None, :]
        grid, order = torch.sort(torch.cat([self.depth_grid, extra], 1), dim=1)
        k = self.c.root_zone_points
        assert bool((order[:, :k + 1] == torch.arange(k + 1, device=order.device)).all()), "points du roc dans la zone racinaire"
        profile_eq = _interp_rows(grid, self.depth_grid, self.profile_eq)
        t_grid = _interp_rows(grid, self.depth_grid, self.t_grid)
        saturated_rock = torch.clamp(base[:, None] + rock[:, None] - torch.maximum(grid, base[:, None]), min=0.0)
        self.depth_grid = grid
        self.profile_eq = profile_eq + 1000.0 * _flat(p.rock_porosity)[:, None] * saturated_rock
        self.t_grid = t_grid + _flat(p.rock_ks)[:, None] * saturated_rock
        self.root_eq = self._root_equilibrium_flat(grid)
        self.total_eq = self.profile_eq + self.root_eq
        self.profile_saturated = self.profile_eq[:, k].reshape(self.shape)
        self.profile_dry = self.profile_eq[:, -1].reshape(self.shape)
        self.root_eq_at_base = self.root_eq[:, k].reshape(self.shape)

    # Lois de départ, remplaçables par un MLP monotone.
    def _saturated_fraction(self, depth: Tensor) -> Tensor:
        return torch.exp(-torch.clamp(depth, min=0.0) / self.c.saturation_depth_scale_m)

    def _stress(self, suction: Tensor) -> Tensor:
        return 1.0 / (1.0 + (torch.clamp(suction, min=0.0) / self.c.stress_psi50_m) ** self.c.stress_shape)

    def _root_equilibrium_flat(self, depth: Tensor) -> Tensor:
        """Eau de la zone racinaire à l'équilibre avec une nappe aux profondeurs `depth` (N, G), N = n P ; mm."""
        p = self.p
        zr = _flat(p.root_depth_m)[:, None, None]
        z = 0.5 * zr * (self.xq + 1.0)
        suction = torch.clamp(depth[..., None] - z, min=0.0)
        e = lambda v: _flat(v)[:, None, None]
        thetas, theta_r, alpha, n, _ = self.root_material
        theta = hydrostatic._vg_theta(suction, e(thetas), e(theta_r), e(alpha), e(n))
        return 1000.0 * 0.5 * zr[..., 0] * (theta * self.wq).sum(-1)

    def _depth(self, root_water: Tensor, profile_water: Tensor) -> Tensor:
        """Profondeur de la nappe (m), (n, P) : sous les racines, l'inverse de l'eau d'équilibre du profil ; profil saturé, l'inverse de l'eau d'équilibre des racines."""
        neg = lambda v: -v
        below = _interp(neg(_flat(profile_water)), neg(self.profile_eq), self.depth_grid)
        k = self.c.root_zone_points
        within = _interp(neg(_flat(root_water)), neg(self.root_eq[:, :k + 1]), self.depth_grid[:, :k + 1])
        full = _flat(profile_water) >= _flat(self.profile_saturated) - 1e-6
        return torch.where(full, within, below).reshape(self.shape)

    def water_table_depth(self, state: HillslopeState) -> Tensor:
        self._use_flux(state)
        return self._depth(state.root_water, state.profile_water)

    def _root_suction(self, root_water: Tensor) -> Tensor:
        _, _, alpha, n, _ = self.root_material
        se = torch.clamp((root_water - self.root_residual) / (self.root_saturated - self.root_residual), 1e-6, 1.0)
        m = 1.0 - 1.0 / n
        return torch.clamp(se ** (-1.0 / m) - 1.0, min=1e-12) ** (1.0 / n) / alpha

    def initial_state(self, depth_m: Tensor) -> HillslopeState:
        """État à l'équilibre hydrostatique pour une nappe à la profondeur donnée, (n, P)."""
        d = _flat(depth_m)
        flux = torch.zeros_like(self.p.fraction) if self.c.steady_flux_profile else None
        if flux is not None:
            self._use_flux(HillslopeState(self.p.fraction, self.p.fraction, flux))
        surface = None
        if self.p.surface_depth_m is not None:
            thetas, theta_r, alpha, n, _ = self.root_material
            surface = 1000.0 * self.p.surface_depth_m * hydrostatic._vg_theta(torch.clamp(depth_m, min=0.0), thetas, theta_r, alpha, n)
        return HillslopeState(root_water=_interp(d, self.depth_grid, self.root_eq).reshape(self.shape), profile_water=_interp(d, self.depth_grid, self.profile_eq).reshape(self.shape), profile_flux=flux, surface_water=surface)

    def total_water(self, state: HillslopeState) -> Tensor:
        """Eau du sol du tronçon (mm), pondérée par la part de chaque position."""
        water = state.root_water + state.profile_water
        if state.surface_water is not None:
            water = water + state.surface_water
        return (water * self.p.fraction).sum(1)

    def _surface_suction(self, surface: Tensor) -> Tensor:
        _, _, alpha, n, _ = self.root_material
        se = torch.clamp((surface - self.surface_residual) / (self.surface_saturated - self.surface_residual), 1e-6, 1.0)
        m = 1.0 - 1.0 / n
        return torch.clamp(se ** (-1.0 / m) - 1.0, min=1e-12) ** (1.0 / n) / alpha

    def _surface_step(self, surface: Tensor, rain: Tensor, dt: float) -> tuple[Tensor, Tensor, Tensor]:
        """Horizon de surface mince sur un pas : la pluie `rain` (mm) entre par incréments égaux ; à chaque incrément une part (s / s_sat)^b ruisselle, l'excès au-delà de la saturation aussi, puis l'horizon se draine vers les racines par gravité au taux de la conductivité de van Genuchten de sa teneur en eau, borné par l'eau au-dessus de la teneur résiduelle. Rend l'eau de l'horizon, le ruissellement et le drainage, en mm."""
        k = self.c.surface_increments
        inc, h = rain / k, dt / k
        top, low = self.surface_saturated, self.surface_residual
        _, _, alpha, n, ks = self.root_material
        runoff = torch.zeros_like(surface)
        drain = torch.zeros_like(surface)
        for _ in range(k):
            share = torch.clamp((surface + 0.5 * inc) / top, 0.0, 1.0) ** self.c.surface_runoff_exponent
            r = inc * share
            surface = surface + inc - r
            over = torch.clamp(surface - top, min=0.0)
            surface = surface - over
            q = torch.minimum(1000.0 * h * hydrostatic._vg_k(self._surface_suction(surface), ks, alpha, n), torch.clamp(surface - low, min=0.0))
            surface = surface - q
            runoff = runoff + r + over
            drain = drain + q
        return surface, runoff, drain

    def step(self, state: HillslopeState, apport: Tensor, etp: Tensor, pumping: Tensor | None = None) -> tuple[HillslopeState, dict]:
        """Un jour. `apport`, `etp`, `pumping` en mm/j par tronçon, (n,)."""
        out = None
        dt = 1.0 / self.c.substeps
        for _ in range(self.c.substeps):
            state, o = self._substep(state, apport, etp, pumping, dt)
            out = o if out is None else {k: out[k] + o[k] for k in o}
        return state, out

    def _vertical_target(self, root: Tensor, profile: Tensor) -> Tensor:
        """Transfert (mm, positif vers le bas) qui met les deux stocks à leur équilibre commun : l'eau totale égale l'eau d'équilibre de la nappe qu'elle produit."""
        total = _flat(root + profile)
        depth = _root_of_decreasing(self.total_eq - total[:, None], self.depth_grid)
        return root - _interp(depth, self.depth_grid, self.root_eq).reshape(self.shape)

    def _lateral_step(self, root: Tensor, profile: Tensor, dt: float) -> tuple[Tensor, Tensor]:
        """Écoulement latéral d'un pas, implicite, de la ligne de partage vers la rivière. Pour chaque position, F(d) = S(d) + dt r(d) − (S + apport amont), S(d) l'eau du profil (augmentée, dans la zone racinaire, de ce qu'il faut aux racines pour y loger la nappe), r(d) la sortie vers l'aval à la profondeur d, la cote de la nappe en aval prise au début du pas. F décroît avec d ; la profondeur de fin de pas est son zéro sur la grille, et la sortie se déduit du bilan. Rend le profil de fin de pas (il peut dépasser la saturation, l'excédent monte ensuite aux racines) et le débit vers la rivière (mm/j rapporté au tronçon)."""
        p = self.p
        n, n_pos = self.shape
        g = self.depth_grid.shape[1]
        grid = self.depth_grid.reshape(n, n_pos, g)
        t_grid = self.t_grid.reshape(n, n_pos, g)
        root_eq = self.root_eq.reshape(n, n_pos, g)
        in_root = grid < p.root_depth_m[..., None]
        # Eau du profil sur la grille : équilibre sous les racines ; au-dessus, saturation plus le complément des racines.
        storage = torch.where(in_root, self.profile_saturated[..., None] + torch.clamp(root_eq - root[..., None], min=0.0), self.profile_eq.reshape(n, n_pos, g))
        head_start = self.elevation - self._depth(root, profile)
        rate = 1000.0 * t_grid * torch.clamp(self.elevation[..., None] - grid, min=0.0) / (self.dx * self.extent)[..., None]
        inflow = torch.zeros_like(profile[:, 0])
        cols = [None] * n_pos
        volume0 = None
        for k in range(n_pos - 1, -1, -1):
            down = head_start[:, k - 1] if k > 0 else (torch.zeros_like(inflow) if p.channel_depth_m is None else -p.channel_depth_m)
            r_k = 1000.0 * t_grid[:, k] * torch.clamp(self.elevation[:, k, None] - grid[:, k] - down[:, None], min=0.0) / (self.dx[:, k] * self.extent[:, k])[:, None]
            available = profile[:, k] + inflow
            f = storage[:, k] + dt * r_k - available[:, None]
            depth = _root_of_decreasing(f, grid[:, k])
            out_rate = _interp(depth, grid[:, k], r_k)
            leaving = torch.minimum(dt * out_rate, torch.clamp(available - self.profile_dry[:, k], min=0.0))
            cols[k] = available - leaving
            volume = leaving * self.extent[:, k]
            if k > 0:
                inflow = volume / self.extent[:, k - 1]
            else:
                volume0 = volume
        del rate
        return torch.stack(cols, 1), volume0 / p.length_m

    def _aquifer_lateral_step(self, profile: Tensor, dt: float) -> tuple[Tensor, Tensor]:
        """Écoulement latéral implicite de la zone saturée de Boussinesq, résolu exactement. Pour l'épaisseur saturée h au-dessus de la base, l'eau mobile vaut 1000 φ h et la sortie vers l'aval dt r = a h (h + e), a = 1000 dt K / (dx L_k), e = z_k − base − H_aval la charge de la position au-dessus de la charge aval quand h = 0 ; le bilan 1000 φ h + a h (h + e) = A, A l'eau mobile disponible, est un trinôme dont la racine positive donne h. Sans écoulement possible (A / (1000 φ) ≤ −e), h = A / (1000 φ). Avec une conductivité supplémentaire qui décroît avec la profondeur (`ks_shallow`), la transmissivité vaut T(h) = K h + K_s m [exp(−(base − h − z_r) / m) − exp(−(base − z_r) / m)] et la sortie c T(h) (h + e) ; le bilan reste croissant et convexe en h, si bien que la méthode de Newton partie de la racine du trinôme sans K_s, qui surestime h, converge par valeurs décroissantes. Rend le profil de fin de pas et le débit vers la rivière (mm/j rapporté au tronçon)."""
        p = self.p
        n_pos = self.shape[1]
        phi, base, k_lat = 1000.0 * p.drainable_porosity, p.profile_depth_m, p.ks_lateral
        retained = self.profile_dry
        head_start = self.elevation - self._depth(torch.zeros_like(profile), profile)
        inflow = torch.zeros_like(profile[:, 0])
        cols = [None] * n_pos
        volume0 = None
        for k in range(n_pos - 1, -1, -1):
            down = head_start[:, k - 1] if k > 0 else (torch.zeros_like(inflow) if p.channel_depth_m is None else -p.channel_depth_m)
            available = profile[:, k] + inflow
            mobile = torch.clamp(available - retained[:, k], min=0.0)
            a = 1000.0 * dt * k_lat[:, k] / (self.dx[:, k] * self.extent[:, k])
            e = self.elevation[:, k] - base[:, k] - down
            still = mobile / phi[:, k]
            bq = phi[:, k] + a * e
            h = (-bq + torch.sqrt(bq * bq + 4.0 * a * mobile)) / (2.0 * a)
            flowing = still > -e
            if p.ks_shallow is None:
                h = torch.where(flowing, h, still)
                leaving = torch.clamp(torch.where(flowing, a * h * (h + e), torch.zeros_like(h)), min=0.0)
            else:
                c = a / k_lat[:, k]
                m, ks = p.shallow_decay_m[:, k], p.ks_shallow[:, k]
                room = base[:, k] - p.root_depth_m[:, k]
                bottom = torch.exp(-room / m)

                def transmissivity(h):
                    top = torch.exp(-torch.clamp(room - h, min=0.0) / m)
                    return k_lat[:, k] * h + ks * m * (top - bottom), k_lat[:, k] + ks * top

                for _ in range(self.c.aquifer_newton_steps):
                    t, dt_dh = transmissivity(h)
                    f = phi[:, k] * h + c * t * (h + e) - mobile
                    h = torch.clamp(h - f / (phi[:, k] + c * (dt_dh * (h + e) + t)), min=0.0)
                h = torch.where(flowing, h, still)
                leaving = torch.clamp(torch.where(flowing, c * transmissivity(h)[0] * (h + e), torch.zeros_like(h)), min=0.0)
            leaving = torch.minimum(leaving, mobile)
            cols[k] = available - leaving
            volume = leaving * self.face_area[:, k]
            if k > 0:
                inflow = volume / self.face_area[:, k - 1]
            else:
                volume0 = volume
        return torch.stack(cols, 1), volume0 / (p.length_m if p.width is None else self.face_area.sum(1))

    def _aquifer_transmissivity(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Transmissivité (m²/j) de la zone saturée de Boussinesq pour l'épaisseur saturée h (n, P), et sa dérivée en h."""
        p = self.p
        t, dt_dh = p.ks_lateral * h, p.ks_lateral.expand_as(h)
        if p.ks_shallow is not None:
            m, ks = p.shallow_decay_m, p.ks_shallow
            room = p.profile_depth_m - p.root_depth_m
            top = torch.exp(-torch.clamp(room - h, min=0.0) / m)
            t = t + ks * m * torch.clamp(top - torch.exp(-room / m), min=0.0)
            dt_dh = dt_dh + ks * top * (h < room).to(h.dtype)
        return t, dt_dh

    def _aquifer_faces(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Débits à travers la face aval de chaque position, Q_k (m²/j par unité de largeur de référence, positif vers la rivière), et leurs dérivées en h_k et h_{k-1}. Transmissivité prise à l'amont du gradient ; la rivière ne réalimente pas le versant."""
        p = self.p
        width = torch.ones_like(h) if p.width is None else p.width
        head = self.elevation - p.profile_depth_m + h
        river = torch.zeros_like(h[:, :1]) if p.channel_depth_m is None else -p.channel_depth_m[:, None]
        down = torch.cat([river, head[:, :-1]], 1)
        grad = (head - down) / self.dx
        t, dt_dh = self._aquifer_transmissivity(h)
        t_down = torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], 1)
        dt_down = torch.cat([torch.zeros_like(t[:, :1]), dt_dh[:, :-1]], 1)
        forward = grad >= 0.0
        coef = width / self.dx
        q = width * torch.where(forward, t, t_down) * grad
        dq_self = torch.where(forward, coef * (dt_dh * (head - down) + t), coef * t_down)
        dq_down = torch.where(forward, -coef * t, coef * (dt_down * (head - down) - t_down))
        dq_down = torch.cat([torch.zeros_like(dq_down[:, :1]), dq_down[:, 1:]], 1)
        return q, dq_self, dq_down

    def _aquifer_residual(self, h: Tensor, h_start: Tensor, area: Tensor, phi: Tensor, dt: float, fixed: Tensor, cap: Tensor):
        """Résidu du bilan implicite de chaque position, m² par unité de largeur, et les trois diagonales du jacobien. Positions fixées : h = plafond."""
        q, dq_self, dq_down = self._aquifer_faces(h)
        q_up = torch.cat([q[:, 1:], torch.zeros_like(q[:, :1])], 1)
        dqup_self = torch.cat([dq_down[:, 1:], torch.zeros_like(q[:, :1])], 1)  # dQ_{k+1} / dh_k
        dqup_up = torch.cat([dq_self[:, 1:], torch.zeros_like(q[:, :1])], 1)  # dQ_{k+1} / dh_{k+1}
        res = phi * area * (h - h_start) + dt * (q - q_up)
        lower = dt * dq_down
        diag = phi * area + dt * (dq_self - dqup_self)
        upper = -dt * dqup_up
        res_fixed = torch.where(fixed, h - cap, res)
        one, zero = torch.ones_like(diag), torch.zeros_like(diag)
        return res_fixed, torch.where(fixed, zero, lower), torch.where(fixed, one, diag), torch.where(fixed, zero, upper), res, q

    def _aquifer_implicit_step(self, profile: Tensor, dt: float) -> tuple[Tensor, Tensor]:
        """Écoulement latéral implicite de la zone saturée de Boussinesq, toutes les positions résolues ensemble (Euler implicite, Newton sur le système tridiagonal). Les positions dont la nappe atteindrait la base des racines sont tenues pleines (ensemble actif) et rendent l'excès, que le débordement du sous-pas fait remonter. Gradient par la dernière itération de Newton à jacobien figé (fonctions implicites). Même interface que `_aquifer_lateral_step`."""
        p = self.p
        phi = p.drainable_porosity
        area = self.face_area
        retained = self.profile_dry
        deficit = torch.clamp(profile - retained, max=0.0)
        h_start = torch.clamp(profile - retained, min=0.0) / (1000.0 * phi)
        cap = p.profile_depth_m - p.root_depth_m
        fixed = torch.zeros_like(h_start, dtype=torch.bool)
        with torch.no_grad():
            h = h_start.detach().clone()
            for _ in range(self.c.implicit_active_passes):
                for _ in range(self.c.implicit_newton_steps):
                    r, lo, di, up, _, _ = self._aquifer_residual(h, h_start.detach(), area.detach(), phi.detach(), dt, fixed, cap.detach())
                    step = _thomas(lo, di, up, r)
                    h = torch.clamp(h - step, min=0.0)
                    if float(step.abs().max()) < self.c.implicit_tolerance_m:
                        break
                _, _, _, _, raw, _ = self._aquifer_residual(h, h_start.detach(), area.detach(), phi.detach(), dt, fixed, cap.detach())
                over = (h > cap.detach()) & ~fixed
                release = fixed & (raw > 0.0)  # excès négatif : la position ne déborde plus
                if not bool(over.any()) and not bool(release.any()):
                    break
                fixed = (fixed | over) & ~release
                h = torch.where(fixed, cap.detach(), h)
            _, lo, di, up, _, _ = self._aquifer_residual(h, h_start.detach(), area.detach(), phi.detach(), dt, fixed, cap.detach())
        r, _, _, _, _, _ = self._aquifer_residual(h, h_start, area, phi, dt, fixed, cap)
        h = torch.clamp(h - _thomas(lo, di, up, r), min=0.0)
        _, _, _, _, raw, q = self._aquifer_residual(h, h_start, area, phi, dt, fixed, cap)
        spill = torch.where(fixed, torch.clamp(-raw, min=0.0), torch.zeros_like(raw))  # m² par unité de largeur
        new = retained + deficit + 1000.0 * phi * h + 1000.0 * spill / area
        # Sortie à la rivière tirée du bilan, pour qu'il ferme exactement : eau mobile perdue par le versant moins l'excès rendu aux positions pleines.
        river = (phi * area * (h_start - h)).sum(1) - spill.sum(1)
        total = p.length_m if p.width is None else area.sum(1)
        return new, 1000.0 * river / total

    def _substep(self, state: HillslopeState, apport: Tensor, etp: Tensor, pumping: Tensor | None, dt: float) -> tuple[HillslopeState, dict]:
        p = self.p
        root, profile = state.root_water, state.profile_water
        self._use_flux(state)
        rain, demand = apport[:, None] * dt, etp[:, None] * dt
        depth = self._depth(root, profile)
        # Surface : la part saturée ruisselle et évapore au taux potentiel dans le profil.
        saturated = torch.clamp(self.saturated_fraction_law(depth), 0.0, 1.0)
        runoff = rain * saturated
        surface = state.surface_water
        if p.surface_depth_m is None:
            root = root + rain - runoff
        else:
            # Horizon de surface mince : il reçoit la pluie hors part saturée, en ruisselle une part qui croît avec son remplissage, draine le reste vers les racines.
            surface, surface_runoff, drain = self._surface_step(surface, rain - runoff, dt)
            runoff = runoff + surface_runoff
            root = root + drain
        evaporation = torch.minimum(demand * saturated, torch.clamp(profile - self.profile_dry, min=0.0))
        profile = profile - evaporation
        # Transpiration selon la succion des racines ; sous un horizon de surface, celui-ci évapore d'abord selon sa propre succion.
        suction = self._root_suction(root)
        if p.surface_depth_m is None:
            transpiration = torch.minimum(demand * (1.0 - saturated) * self.stress_law(suction), torch.clamp(root - self.root_residual, min=0.0))
        else:
            open_demand = demand * (1.0 - saturated)
            soil_evaporation = torch.minimum(open_demand * self.stress_law(self._surface_suction(surface)), torch.clamp(surface - self.surface_residual, min=0.0))
            surface = surface - soil_evaporation
            evaporation = evaporation + soil_evaporation
            transpiration = torch.minimum((open_demand - soil_evaporation) * self.stress_law(suction), torch.clamp(root - self.root_residual, min=0.0))
        root = root - transpiration
        # Échange vertical de Darcy, arrêté à l'équilibre commun des deux stocks.
        depth = self._depth(root, profile)
        suction = self._root_suction(root)
        target = self._vertical_target(root, profile)
        gap = torch.clamp(depth - 0.5 * p.root_depth_m, min=0.05)
        gradient = 1.0 - suction / gap
        _, _, root_alpha, root_n, root_ks = self.root_material
        k_down = hydrostatic._vg_k(suction, root_ks, root_alpha, root_n)
        if p.ks_macropore is not None:
            k_down = k_down + p.ks_macropore * torch.exp(-suction / self.c.macropore_suction_m)
        k_up = hydrostatic._vg_k(torch.clamp(depth - p.root_depth_m, min=0.0), p.ks_vertical, p.alpha, p.n)
        down = torch.minimum(1000.0 * dt * k_down * torch.clamp(gradient, min=0.0), torch.clamp(target, min=0.0))
        up = torch.minimum(1000.0 * dt * k_up * torch.clamp(-gradient, min=0.0), torch.clamp(-target, min=0.0))
        root = root - down + up
        profile = profile + down - up
        profile_flux = state.profile_flux
        if self.c.steady_flux_profile:
            k_matrix = hydrostatic._vg_k(suction, root_ks, root_alpha, root_n)
            exchange = (down * k_matrix / torch.clamp(k_down, min=1e-30) - up) / dt
            profile_flux = self._relax_flux(profile_flux, exchange, self._depth(root, profile), dt)
        # Écoulement latéral implicite.
        if p.drainable_porosity is None:
            profile, baseflow = self._lateral_step(root, profile, dt)
        else:
            profile, baseflow = self._aquifer_lateral_step(profile, dt) if self.c.lateral_scheme == "sweep" else self._aquifer_implicit_step(profile, dt)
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
        return HillslopeState(root_water=root, profile_water=profile, profile_flux=profile_flux, surface_water=surface), out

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


def _thomas(lower: Tensor, diag: Tensor, upper: Tensor, rhs: Tensor) -> Tensor:
    """Résout, ligne par ligne, le système tridiagonal (n, P) : lower[k] x[k-1] + diag[k] x[k] + upper[k] x[k+1] = rhs[k] (algorithme de Thomas)."""
    n_pos = diag.shape[1]
    c, d = [None] * n_pos, [None] * n_pos
    c[0] = upper[:, 0] / diag[:, 0]
    d[0] = rhs[:, 0] / diag[:, 0]
    for k in range(1, n_pos):
        m = diag[:, k] - lower[:, k] * c[k - 1]
        c[k] = upper[:, k] / m
        d[k] = (rhs[:, k] - lower[:, k] * d[k - 1]) / m
    x = [None] * n_pos
    x[-1] = d[-1]
    for k in range(n_pos - 2, -1, -1):
        x[k] = d[k] - c[k] * x[k + 1]
    return torch.stack(x, 1)


def _interp_rows(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """Interpolation linéaire de plusieurs points par ligne : x (N, M) dans xp (N, G) croissant, valeurs fp (N, G)."""
    g = xp.shape[1]
    idx = torch.searchsorted(xp.detach().contiguous(), x.detach().contiguous()).clamp(1, g - 1)
    lo = idx - 1
    x0, x1 = xp.gather(1, lo), xp.gather(1, idx)
    a = torch.clamp((x - x0) / torch.clamp(x1 - x0, min=1e-12), 0.0, 1.0)
    return fp.gather(1, lo) * (1.0 - a) + fp.gather(1, idx) * a


def uniform_params(n_reaches: int, positions: tuple[float, ...], dtype=torch.float64, **values) -> HillslopeParams:
    """Paramètres uniformes pour les bancs : `positions` donne les parts de surface de la rivière à la ligne de partage, `values` une valeur par champ."""
    f = torch.tensor(positions, dtype=dtype)[None, :].expand(n_reaches, -1).clone()
    full = lambda v: torch.full_like(f, float(v))
    args = {}
    for field in fields(HillslopeParams):
        if field.name == "fraction":
            args[field.name] = f
        elif field.name == "channel_depth_m":
            args[field.name] = None if values.get(field.name) is None else torch.full((n_reaches,), float(values[field.name]), dtype=dtype)
        elif field.name in ("length_m", "slope"):
            args[field.name] = torch.full((n_reaches,), float(values[field.name]), dtype=dtype)
        elif field.name in ("decay_length_m", "ks_macropore", "rock_thickness_m", "rock_porosity", "rock_ks", "drainable_porosity", "ks_shallow", "shallow_decay_m", "width", "elevation_m", "root_thetas", "root_theta_r", "root_alpha", "root_n", "root_ks_vertical", "surface_depth_m") and values.get(field.name) is None:
            args[field.name] = None
        else:
            args[field.name] = full(values[field.name])
    return HillslopeParams(**args)
