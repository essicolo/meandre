"""Sol à N tranches (`column.deep_slices`), écrit le 2026-11-29.

Motif (registre R690). Avec le profil jusqu'au roc, l'écoulement latéral de la couche 3 lisait sa transmissivité dans une table d'équilibre hydrostatique, fonction de la teneur en eau moyenne de la couche. Quand la nappe approche du sommet, la frange capillaire occupe toute la zone non saturée : la teneur en eau ne varie presque plus d'un point de la table au suivant alors que la transmissivité et l'épaisseur saturée varient encore. La dérivée implicite, prise par une différence finie qui sortait du dernier segment de la table, ne coïncidait plus avec la dérivée vue par la rétropropagation, et le gradient d'un tronçon saturé et gelé croissait de deux à trois fois par jour (tronçon 2390 du Saint-Laurent sud-ouest, février 2007), assez pour tripler le facteur de versant de tout le domaine en une époque.

Ici les couches 2 et 3 deviennent un seul sol, aux paramètres de la couche 3 (porosité, conductivité à saturation corrigée de la viscosité, courbe de rétention), sur l'épaisseur Z2 + Z3 du profil jusqu'au roc, découpé en N tranches égales d'épaisseur Δz. La couche 1 est inchangée (infiltration, ruissellement, évaporation du sol). Chaque tranche a sa teneur en eau et sa succion ; la nappe n'est plus lue dans une table, elle est la frontière du bloc de tranches saturées qui repose sur la base.

Flux, en m/h par unité de surface de sol, positifs vers le bas :
- entre la couche 1 et la tranche 1, q = k (2 (ψ_s1 − ψ1) / (z1 + Δz) + 1) ; entre tranches voisines, q = k ((ψ_i+1 − ψ_i) / Δz + 1), ψ succion positive, k conductivité d'interface selon `column.interlayer_conductivity` (harmonique, géométrique ou maximum) ; base fermée ;
- écoulement latéral de Dupuit-Forchheimer de chaque tranche, l_i = f K(θ_i) Δz (sin β + 2 h / L) / L, f le facteur de versant de la couche 3 déclarée, L la longueur de versant ; h = Σ Δz K(θ_j) / K_s, épaisseur saturée équivalente : elle vaut l'épaisseur du bloc saturé quand les autres tranches sont sèches et varie continûment avec la teneur en eau, sans table. Sur terrain plat et colonne saturée, la loi est celle de Boussinesq, 2 f K_s h² / L².

Lit de la rivière (`column.river_bed_depth`, 2026-12-01). Sans lit, la face de sortie de Dupuit est toute l'épaisseur saturée depuis la base fermée, comme si le lit était incisé jusqu'au roc. Avec un lit à la profondeur d sous la surface (m, par tronçon), seule la part de chaque tranche au-dessus du lit s'écoule : a_i = clamp(d − z1 − (i − 1) Δz, 0, Δz) (m), et l_i = f K(θ_i) a_i (sin β + 2 h_b / L) / L (m/h par unité de surface), h_b = Σ a_j K(θ_j) / K_s la hauteur saturée équivalente au-dessus du lit (m), égale à max(z_nappe − z_lit, 0) pour un bloc saturé qui repose sur la base. Dimensions : K en m/h, a et h_b en m, L en m, donc f K a / L en m/h, multiplié par un gradient sans dimension ; divisé par Δz (m) dans le taux de la tranche, en 1/h. Une tranche entièrement sous le lit n'a aucune sortie latérale ; l'eau sous le lit ne quitte le profil que par l'ETR ou en remontant au-dessus du lit. Sans lit (« none »), a_i = Δz et le code est celui d'avant, au bit près.

Zone saturée au-dessus de l'exutoire (`column.slice_lateral_flow = saturated_thickness`, audit physique du 2026-12-01, défaut 2). La loi précédente fait s'écouler chaque tranche à la conductivité de sa teneur moyenne, eau sous tension comprise ; avec K = K_s Se, une tranche non saturée se vide comme un réservoir linéaire, sa succion monte et l'eau sous le lit remonte par Darcy pour sortir (banc de récession de l'audit, profil de 9 m, lit à 0,8 m, f = 100 : 0,2 à 0,6 mm/j après deux ans sans pluie, 65 à 408 mm venus de sous le lit). Or seule l'eau à pression positive sort dans une face de suintement. Dans chaque tranche, la surface de pression nulle est placée à la profondeur du centre plus la succion de la tranche, z_n,i = z_c,i + ψ_i (équilibre hydrostatique dans la tranche, ψ négative sous pression) ; l'épaisseur saturée de la tranche au-dessus de l'exutoire vaut w_i = clamp(a_i − max(Δz / 2 + ψ_i, 0), 0), a_i la part de la tranche au-dessus de l'exutoire (m). Écoulement : l_i = f K_s w_i G / L (m/h par unité de surface), transmissivité de Dupuit-Forchheimer K_s w_i de la zone saturée, h = Σ w_j la hauteur de nappe au-dessus de l'exutoire. Une tranche entièrement sous tension (ψ_i ≥ Δz / 2) ou sous l'exutoire n'a aucune sortie. La frange capillaire n'est pas comptée : sous la loi d'Ippisch elle vaut l'entrée d'air, 2 cm. Approximation : la position de la nappe est lue dans la teneur moyenne d'une tranche de 0,7 à 2,5 m, sans interpolation entre tranches. La sortie linéarisée l + (∂l/∂θ) d peut devenir négative (dérivée 1 / S_s sous pression, bornée à zéro) ; la part négative est reprise à la tranche, ce qui ferme le bilan.

Charge motrice (`column.slice_lateral_gradient`, audit, défaut 6). Par défaut G = sin β + 2 h / L : la pente du terrain s'ajoute à la charge quelle que soit la position du lit, et un tronçon de plaine ne se vide presque pas. « outlet_head » suit Dupuit-Boussinesq sur un versant (Troch et al. 2003, q = −K h (cos α ∂h/∂x + sin α), α la pente du substratum, cos α pris à 1) ramené à un réservoir : la nappe moyenne se vide vers l'exutoire du versant, à mi-longueur L / 2. L'exutoire est le lit, ou le pied du substratum s'il est plus haut que le lit ; le substratum est supposé parallèle au terrain, son pied est à base + (L / 2) sin β sous la surface moyenne. G = 2 h_o / L, h_o = h + max(z_exutoire − base, 0) la hauteur de la nappe au-dessus de l'exutoire. Sans lit, ou lit plus bas que le pied du substratum, G = 2 h / L + sin β, la loi par défaut ; lit dans le profil, G = 2 h_lit / L et la pente n'agit plus que par la profondeur du lit, qui doit alors porter le relief du versant (repère du lit, défaut 3 de l'audit, traité ailleurs).

Transmissivité sous le lit (`column.slice_transmissivity_below_bed`, 2026-12-04). Par défaut seule l'épaisseur saturée au-dessus du lit conduit, donc l'écoulement varie comme h² et la décrue d'étiage est hyperbolique (Saint-Laurent sud-ouest, juin à septembre 2019-2021 : baisse de 0,03 par jour sous 10 % du débit moyen, 0,09 à 0,11 observé). Dupuit-Forchheimer met en mouvement toute l'épaisseur saturée : l_i = f K_s e_i 2 h / L², e_i l'épaisseur saturée de la tranche, sous le lit comprise, soit q = 2 f K_s h (h + D) / L², D l'épaisseur saturée sous le lit (Hooghoudt 1940). La convergence des lignes de courant vers la rivière n'est pas comptée : elle réduit D de 1 / (1 + 8 D / (π L) ln(D / u)), environ 10 % pour D = 8 m, L = 200 m et un périmètre mouillé u de 3 m.

Conductivité décroissante (`column.conductivity_decay`, 2026-12-04 pour les tranches). K(d) = K_s exp(−d / e), d la profondeur sous le sommet des tranches et e la sortie conductivity_decay_length du champ (Fan et al. 2013) ; K_s est alors la conductivité du sommet. Verticalement, la valeur au centre de chaque tranche, dont la moyenne géométrique redonne la conductivité de l'interface ; latéralement, la transmissivité intégrée entre la nappe et le bas de la tranche, K_s e [exp(−d_nappe / e) − exp(−d_bas / e)].

Pluie du jour (`column.slice_rain_duration_hours`, audit, défaut 9). Par défaut l'apport est étalé sur 24 h et l'infiltration vaut min(apport / 24 h, K_s1) : un orage de 30 mm en 3 h s'infiltre entier dans une argile de 2 mm/h. Avec une durée D, l'apport tombe pendant les D premières heures du jour et l'excédent sur K_s1 ruisselle. Aucune durée n'est tirée des données. LIMITE NON CORRIGÉE : la part ruisselée sur aire saturée, apport × (θ1 / θ_s1)^b (column.saturated_area_exponent), lit la teneur totale (non la saturation effective) des 15 cm de la couche 1 ; l'aire saturée devrait se déduire de la position de la nappe sur le versant, une fois le repère du lit corrigé.

Pression dans la zone saturée. La rétention ne donne pas de pression positive. Au-delà de la saturation, la tranche stocke de l'eau par compressibilité, forme mixte de Richards : θ = θ_s + S_s p, p la pression en mètres d'eau, S_s l'emmagasinement spécifique (`column.slice_specific_storage_per_m`) ; la succion vaut ψ_sat − (θ − θ_s) / S_s, ψ_sat la succion de la courbe à saturation (l'entrée d'air). La succion est ainsi continue et strictement décroissante en teneur en eau sur tout le domaine, la charge hydrostatique de la zone saturée émerge des échanges de Darcy (une colonne au repos y reste au repos), et la jacobienne est exacte partout. Une première écriture, charge hydrostatique posée sur le bloc de tranches saturées reposant sur la base, avait une dérivée nulle dans le bloc et un saut à sa frontière : avec 24 tranches, le pas implicite figeait la colonne.

Schéma. Pas égaux (`column.n_substeps` par jour), Euler linéairement implicite : (I − Δt A) d = Δt F, A la jacobienne EXACTE de F par rapport aux teneurs en eau, assemblée à partir des dérivées de K et ψ de chaque tranche, elles-mêmes prises par différentiation automatique sur la loi réellement employée, et détachée (méthode de Rosenbrock). La dérivée d'un pas par rapport à l'état vaut alors (I − Δt A)⁻¹, de module au plus un quand les flux drainent, quelle que soit leur raideur. Les sorties latérales sont comptées au point linéarisé, l + (∂l/∂θ) d, ce qui ferme le bilan exactement. Le débordement d'une tranche saturée remonte vers la tranche du dessus, puis vers la couche 1, et ruisselle quand le profil est plein ; une teneur négative est refoulée depuis la tranche du dessous.

Franchissement de la saturation (`column.slices_saturation_scheme`, 2026-11-30). Le pas linéairement implicite (« linear », défaut) prend sa jacobienne au début du sous-pas. Quand une tranche non saturée y franchit la saturation, la pente de la succion passe de celle de la rétention à 1/S_s (1000 m par unité de teneur en eau) ; à 64 sous-pas, sables et loams sableux oscillent alors autour de la saturation, jusqu'à θ = 1,73 et à 1380 mm d'eau créée en un jour (banc tests/test_slices_saturation.py). « newton » résout le même pas implicite, résidu x − x_n − Δt F(x) écrit sur la teneur en eau (forme mixte de Celia, Bouloutas et Zarba 1990, conservative à chaque itéré), par `column.slices_newton_iterations` itérations sans gradient à jacobienne recalculée ; un itéré qui franchit la saturation par le bas s'y arrête et la jacobienne y est prise du côté sous pression (changement de variable primaire de Forsyth, Wu et Pruess 1995 ; sans cet arrêt, trois itérations recréent 990 mm d'eau sur le sable). Un dernier pas différentiable part de l'itéré détaché : sa dérivée par rapport à l'état de départ vaut (I − Δt A)⁻¹, celle du théorème des fonctions implicites, et le graphe ne garde qu'une évaluation des flux par sous-pas comme le schéma linéaire.

Lois (`column.slice_retention`) :
- gardner_kirchhoff (défaut) : rétention exponentielle Se = exp(−a ψ) et K = K_s exp(−a ψ) = K_s Se (Gardner 1958), dont le potentiel de flux matriciel de Kirchhoff, Φ = K / a, est linéaire en K. Règle pour a : même succion de demi-saturation que la courbe de van Genuchten du tronçon, ψ½ = (2^(1/m) − 1)^(1/n) / α, d'où a = ln 2 / ψ½ ; c'est la taille de pore médiane, la seule grandeur que deux formes aussi différentes puissent partager. Pente de rétention non nulle à saturation, conductivité linéaire en teneur en eau.
- van_genuchten_ippisch : Mualem-van Genuchten modifiée par une succion d'entrée d'air ψ_e (Ippisch, Vogel et Bastian 2006), Se = [1 + (α ψ)^n]^−m / S_c pour ψ ≥ ψ_e, S_c = [1 + (α ψ_e)^n]^−m, et K = K_s Se^½ {[1 − (1 − (Se S_c)^(1/m))^m] / [1 − (1 − S_c^(1/m))^m]}², ψ_e le réglage `column.slice_air_entry_m`. La dérivée de K à saturation devient finie, mais reste raide : au tronçon 2390 (n = 1,38, ψ_e = 2 cm), K perd 3 % pour une désaturation de 7e-5 et 37 % pour 3e-3 ; sous le pas linéairement implicite, la jacobienne d'un jour d'une colonne saturée atteint 158 en norme 1 et la récession ne converge pas en N (banc du 2026-11-29). Sous le schéma de Newton elle est stable et convergée à 64 sous-pas (sable, loam sableux, loam, argile ; tests/test_slices_audit.py, 2026-12-01). Vérifiée contre une écriture indépendante d'Ippisch et al. (2006) ; reçoit α, n, θ_r appris (vg_alpha_deep, vg_n_deep, table de texture) par vg_alpha3, vg_n3, theta_r3. C'est la loi de la recette de l'audit (défaut 1 : sous Gardner, K / K_s = 0,7 à Se = 0,7 pour un loam, contre 0,020).

Gel. Le frein de chaque flux suit `column.frozen_throttle` comme dans le clone : la part gelée de la couche 1 pour tous les flux par défaut, si bien que 20 cm de gel sans neige coupent l'écoulement latéral de tout le profil jusqu'au roc (audit, défaut 5) ; avec per_layer, la part gelée de la tranche qui porte le flux (l'infiltration et l'échange couche 1 - tranche 1 gardent la part gelée de la couche 1). L'impédance de la glace (`column.frozen_conductivity = ice_impedance`) n'est pas écrite pour les tranches et lève une erreur.

Transpiration. La colonne calcule toujours l'ETR des couches 2 et 3 sur leurs anciennes épaisseurs (distribution racinaire, stress hydrique), à partir des teneurs moyennes des tranches qui les recouvrent ; chaque ETR est répartie sur ces tranches au prorata de l'épaisseur recouverte.

Non écrit : percolation vers le roc ou la nappe (la base est fermée ; un processus de percolation déclaré sur la couche 3 lève une erreur), succion d'interface hydrostatique, chemin de succion entre couches.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch import nn

from meandre.hydrotel.bv3c2 import DT_H, vg_K, vg_psi
from meandre.utils import settings

# Saturation effective minimale des tranches : sous elle la succion de van Genuchten diverge ; même plancher que vg_psi du clone.
_SE_MIN = 1e-3


def overlap_weights(z2: Tensor, z3: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor]:
    """Épaisseur de chaque tranche recouverte par l'ancienne couche 2 et par l'ancienne couche 3, (M, N) en m, et l'épaisseur Δz (M,)."""
    dz = (z2 + z3) / n
    i = torch.arange(n, device=z2.device, dtype=z2.dtype)
    top = i[None, :] * dz[:, None]
    bottom = top + dz[:, None]
    w2 = torch.clamp(torch.minimum(bottom, z2[:, None]) - top, min=0.0)
    w2 = torch.minimum(w2, dz[:, None])
    w3 = dz[:, None] - w2
    return w2, w3, dz


def slices_from_layers(theta2: Tensor, theta3: Tensor, z2: Tensor, z3: Tensor, n: int) -> Tensor:
    """Teneurs des tranches qui conservent l'eau des couches 2 et 3 : θ_i = (w2_i θ2 + w3_i θ3) / Δz."""
    w2, w3, dz = overlap_weights(z2, z3, n)
    return (w2 * theta2[:, None] + w3 * theta3[:, None]) / dz[:, None]


def layers_from_slices(slices: Tensor, z2: Tensor, z3: Tensor) -> tuple[Tensor, Tensor]:
    """Teneurs moyennes des anciennes couches 2 et 3, pondérées par l'épaisseur recouverte : l'eau totale est conservée."""
    w2, w3, _ = overlap_weights(z2, z3, slices.shape[1])
    return (w2 * slices).sum(1) / torch.clamp(z2, min=1e-9), (w3 * slices).sum(1) / torch.clamp(z3, min=1e-9)


class SliceLaw:
    """Rétention et conductivité des tranches, (M, N) ; paramètres de la couche 3 par tronçon, (M,)."""

    def __init__(self, kind: str, thetas: Tensor, theta_r: Tensor, alpha: Tensor, n: Tensor, ks: Tensor, air_entry_m: float, specific_storage_per_m: float, pressured_at_saturation: bool = False, ks_profile: Tensor | None = None) -> None:
        if kind not in ("van_genuchten_ippisch", "gardner_kirchhoff"):
            raise ValueError(f"column.slice_retention inconnu : {kind!r} (attendu van_genuchten_ippisch ou gardner_kirchhoff)")
        self.kind = kind
        c = lambda v: v[:, None]
        self.thetas, self.theta_r, self.alpha, self.n, self.ks = c(thetas), c(theta_r), c(alpha), c(n), c(ks)
        # Conductivite a saturation de chaque tranche en part de celle du sommet, (M, N) (column.conductivity_decay).
        if ks_profile is not None:
            self.ks = self.ks * ks_profile
        self.m = 1.0 - 1.0 / self.n
        self.storage = float(specific_storage_per_m)
        # A la saturation exacte, la succion (continue) prend la pente du cote sous pression plutot que celle de la courbe de retention.
        self.pressured_at_saturation = bool(pressured_at_saturation)
        if kind == "van_genuchten_ippisch":
            self.psi_e = torch.full_like(self.alpha, float(air_entry_m))
            self.s_c = (1.0 + (self.alpha * self.psi_e) ** self.n) ** (-self.m)
            self.k_norm = (1.0 - (1.0 - self.s_c ** (1.0 / self.m)) ** self.m) ** 2
        else:
            psi_half = (2.0 ** (1.0 / self.m) - 1.0) ** (1.0 / self.n) / self.alpha
            self.a = math.log(2.0) / psi_half
            self.psi_e = torch.zeros_like(self.alpha)

    def se(self, theta: Tensor) -> Tensor:
        # A saturation et au-dela, Se = 1 de derivee nulle : une tranche pleine ne peut pas conduire davantage, et la derivee de clamp au bord
        # (un) gonflerait l'ecoulement lateral linearise d'une tranche qui recoit de l'eau qu'elle rendra par debordement.
        x = (theta - self.theta_r) / torch.clamp(self.thetas - self.theta_r, min=1e-6)
        return torch.where(theta >= self.thetas, torch.ones_like(x), torch.clamp(x, _SE_MIN, 1.0))

    def psi(self, theta: Tensor) -> Tensor:
        """Succion (m, positive ; negative quand l'eau est sous pression). Au-dela de la saturation, forme mixte de Richards : psi = psi_sat − (theta − theta_s) / S_s."""
        se = self.se(theta)
        if self.kind == "gardner_kirchhoff":
            unsat = -torch.log(se) / self.a
        else:
            x = (se * self.s_c) ** (-1.0 / self.m) - 1.0
            unsat = torch.clamp(x, min=1e-12) ** (1.0 / self.n) / self.alpha
        pressured = self.psi_e - (theta - self.thetas) / self.storage
        if self.pressured_at_saturation:
            return torch.where(theta >= self.thetas, pressured, unsat)
        return torch.where(theta > self.thetas, pressured, unsat)

    def k(self, theta: Tensor) -> Tensor:
        se = self.se(theta)
        if self.kind == "gardner_kirchhoff":
            return self.ks * se
        inner = 1.0 - torch.clamp(1.0 - (se * self.s_c) ** (1.0 / self.m), min=0.0) ** self.m
        return self.ks * se.sqrt() * inner ** 2 / self.k_norm


def _value_and_slope(fn, x: Tensor) -> tuple[Tensor, Tensor]:
    """Valeur et dérivée d'une fonction élément par élément, détachées : la dérivée est celle de la loi réellement employée."""
    # Derivee en mode direct (torch.func.jvp), sans graphe et compilable : la retropropagation locale parcourait a chaque appel le graphe
    # des parametres du champ spatial et coutait 97 % du temps du sol a tranches (23 ms par appel sur 10 troncons, 2026-12-02, R705).
    with torch.no_grad():
        value, slope = torch.func.jvp(fn, (x.detach(),), (torch.ones_like(x),))
    # Une branche ecartee par torch.where garde sa derivee partielle : pente nulle fois derivee infinie (conductivite a la saturation) donne nan,
    # que la retropropagation masquait en zero. La derivee vraie y est nulle, la loi etant constante au-dela de la saturation.
    return value.detach(), torch.nan_to_num(slope.detach(), nan=0.0)


def solve_small(m: Tensor, b: Tensor) -> Tensor:
    """Résout m x = b, m (n, k, k) et b (n, k), par élimination de Gauss sans pivot, opération par opération donc compilable.

    torch.linalg.solve passe par une routine générale à chaque appel : une moitié du temps d'une passe du sol à six tranches (2026-12-03). I − Δt A est proche de l'identité pour un sous-pas court ; sans pivot, la précision se contrôle sur le résidu (tests/test_slices_compact_solver.py).
    """
    k = m.shape[-1]
    rows = [m[:, i] for i in range(k)]
    rhs = [b[:, i] for i in range(k)]
    for i in range(k):
        pivot = 1.0 / rows[i][:, i]
        for j in range(i + 1, k):
            f = rows[j][:, i] * pivot
            rows[j] = rows[j] - f[:, None] * rows[i]
            rhs[j] = rhs[j] - f * rhs[i]
    x: list = [None] * k
    for i in range(k - 1, -1, -1):
        acc = rhs[i]
        for j in range(i + 1, k):
            acc = acc - rows[i][:, j] * x[j]
        x[i] = acc / rows[i][:, i]
    return torch.stack(x, 1)


def _interface(ka: Tensor, kb: Tensor, rule: str) -> tuple[Tensor, Tensor, Tensor]:
    """Conductivité d'interface et ses dérivées par rapport à ka et kb."""
    if rule == "harmonic":
        s = torch.clamp(ka + kb, min=1e-30)
        return 2.0 * ka * kb / s, 2.0 * kb * kb / s ** 2, 2.0 * ka * ka / s ** 2
    if rule == "geometric":
        # Nulle des qu'une des deux l'est, comme dans bv3c2 : la racine a une derivee infinie en zero, et un plancher de 1e-60 vaut zero en simple
        # precision ; une tranche seche rendait le gradient de tout le bloc non fini (2026-12-03, R706).
        product = ka * kb
        wet = product > 0.0
        k = torch.where(wet, torch.sqrt(torch.where(wet, product, torch.ones_like(product))), torch.zeros_like(product))
        return k, 0.5 * k / torch.clamp(ka, min=1e-30), 0.5 * k / torch.clamp(kb, min=1e-30)
    if rule == "max":
        wa = (ka >= kb).to(ka.dtype)
        return torch.maximum(ka, kb), wa, 1.0 - wa
    raise ValueError(f"column.interlayer_conductivity = {rule!r} n'est pas ecrit pour les tranches profondes (attendu harmonic, geometric ou max)")


class DeepSliceSoil(nn.Module):
    """Pas journalier du sol à couche 1 et N tranches profondes ; même interface de production que BV3C2Clone."""

    def __init__(self, n_slices: int, n_substep: int, frozen_gate_continuous: bool = False) -> None:
        super().__init__()
        self.frozen_gate_continuous = bool(frozen_gate_continuous)
        if n_slices < 2:
            raise ValueError("column.deep_slices doit valoir au moins 2")
        self.n_slices = int(n_slices)
        self.n_substep = int(n_substep)

    def forward(self, theta1: Tensor, slices: Tensor, apport_mm: Tensor, etp_mm: Tensor, frozen_depth_cm: Tensor, swe_mm: Tensor, p: dict, etr1_mm: Tensor, etr_slices_mm: Tensor, etp_water_mm: Tensor | None = None):
        """Retourne prod_surf, prod_hypo, prod_base (mm, tronçon), recharge (mm), theta1, tranches et diagnostics."""
        n = self.n_slices
        z1, z2, z3 = p["z1"], p["z2"], p["z3"]
        ths1, ks1 = p["thetas1"], p["ks1"]
        fsa, fse, fsi = p["fsa"], p["fse"], p["fsi"]
        coef_rech = p["coef_recharge"]
        if p.get("vg_alpha1") is None:
            raise ValueError("column.deep_slices demande column.retention = 'van_genuchten'")
        if settings.get("column.frozen_conductivity") != "gate":
            raise ValueError("column.deep_slices n'est ecrit que pour column.frozen_conductivity = 'gate'")
        profile = p.get("soil_profile")
        factor = None
        for q in getattr(profile, "processes", ()):
            if q.kind == "percolation" and q.layer == 3:
                raise ValueError("column.deep_slices : la base des tranches est fermee ; un processus de percolation de la couche 3 n'est pas ecrit")
            if q.kind == "lateral" and q.layer == 3:
                if q.form != "BASE_DUPUIT":
                    raise ValueError(f"column.deep_slices : l'ecoulement lateral de la couche 3 doit etre BASE_DUPUIT, pas {q.form}")
                factor = q.params["factor"]
        if factor is None:
            raise ValueError("column.deep_slices demande un ecoulement lateral BASE_DUPUIT declare sur la couche 3 : il donne le facteur de versant")
        factor = torch.as_tensor(factor, dtype=theta1.dtype, device=theta1.device)
        length = torch.clamp(torch.as_tensor(p["hillslope_length_m"], dtype=theta1.dtype, device=theta1.device), min=1.0)
        bed = p.get("river_bed_depth_m")

        # Ruissellement avant le sol : aire contributive ou part saturee, comme le clone.
        apport_total_mm = apport_mm
        runoff_before = torch.zeros_like(apport_mm)
        if [q for q in getattr(profile, "processes", ()) if q.kind == "runoff"]:
            raise ValueError("column.deep_slices : les processus de ruissellement declares ne sont pas ecrits")
        _vsa = settings.get("column.saturated_area_exponent")
        # Ruissellement des aires saturees a chaque sous-pas (column.slices_substep_runoff) : calcule une fois par jour sur l'humidite du matin, il faisait osciller la couche 1.
        sub_b = None
        if settings.get("column.slices_substep_runoff"):
            if p.get("saturated_fraction") is not None or _vsa is None:
                raise ValueError("column.slices_substep_runoff demande column.saturated_area_exponent, et ne lit pas une part saturee deja calculee (nappe)")
            sub_b = p["vsa_exponent"] if settings.get("column.saturated_area_exponent_from_field") and p.get("vsa_exponent") is not None else torch.full_like(apport_mm, float(_vsa))
            sub_imp = p.get("frozen_impermeable_share")
            sub_imp = torch.zeros_like(apport_mm) if sub_imp is None else torch.clamp(sub_imp, 0.0, 1.0)
        if sub_b is not None:
            _vsa = None
        elif p.get("saturated_fraction") is not None:
            _r = apport_mm * torch.clamp(p["saturated_fraction"], 0.0, 1.0)
            apport_mm = apport_mm - _r
            runoff_before = runoff_before + _r
            _vsa = None
        if _vsa is not None:
            _se1 = torch.clamp(theta1 / torch.clamp(ths1, min=1e-6), 0.0, 1.0)
            if settings.get("column.saturated_area_exponent_from_field") and p.get("vsa_exponent") is not None:
                _r = apport_mm * torch.clamp(_se1, min=1e-6) ** p["vsa_exponent"]
            else:
                _r = apport_mm * _se1 ** float(_vsa)
            apport_mm = apport_mm - _r
            runoff_before = runoff_before + _r

        prec = (apport_mm / 1000.0) / DT_H
        frozen = (frozen_depth_cm > 0.0) & (swe_mm < settings.get("column.frozen_gate_snow_cutoff_mm"))
        gate_amp = settings.get("column.frozen_gate_amplitude")
        froz_frac = torch.clamp(frozen_depth_cm / 100.0 / z1, 0.0, 1.0)
        throttle1 = torch.where(frozen, torch.clamp(1.0 - gate_amp * froz_frac, 0.0, 1.0), torch.ones_like(theta1))
        dz = (z2 + z3) / n
        if settings.get("column.frozen_throttle") == "per_layer" and p.get("frozen_share_slices") is not None:
            # Part gelee de l'eau de chaque tranche posee par le module de gel (frost.frozen_share, de la tranche la plus haute a la plus basse),
            # integree sur la tranche d'apres la temperature de chaque profondeur, isolation de la neige comprise : pas de seuil de neige ici.
            # Sous column.frozen_infiltration = impermeable_fraction ou ice_impedance, frozen_depth_cm n'est plus la vraie profondeur du gel.
            share = torch.clamp(p["frozen_share_slices"].to(theta1), 0.0, 1.0)
            throttle = torch.clamp(1.0 - gate_amp * share, 0.0, 1.0)
        elif settings.get("column.frozen_throttle") == "per_layer":
            depth = frozen_depth_cm / 100.0
            i = torch.arange(n, device=theta1.device, dtype=theta1.dtype)
            share = torch.clamp((depth[:, None] - z1[:, None] - i[None, :] * dz[:, None]) / dz[:, None], 0.0, 1.0)
            throttle = torch.where(frozen[:, None], torch.clamp(1.0 - gate_amp * share, 0.0, 1.0), torch.ones_like(share))
        else:
            throttle = throttle1[:, None].expand(-1, n)
        if bed is not None:
            # Epaisseur de chaque tranche au-dessus du lit (m), (M, N).
            _i = torch.arange(n, device=theta1.device, dtype=theta1.dtype)
            above = torch.minimum(torch.clamp(bed.to(theta1)[:, None] - z1[:, None] - _i[None, :] * dz[:, None], min=0.0), dz[:, None])
            cl_bed = (factor / length)[:, None] * above
        lateral_flow = settings.get("column.slice_lateral_flow")
        lateral_gradient = settings.get("column.slice_lateral_gradient")
        if lateral_flow not in ("mean_conductivity", "saturated_thickness"):
            raise ValueError(f"column.slice_lateral_flow inconnu : {lateral_flow!r} (attendu mean_conductivity ou saturated_thickness)")
        if lateral_gradient not in ("terrain_slope", "outlet_head"):
            raise ValueError(f"column.slice_lateral_gradient inconnu : {lateral_gradient!r} (attendu terrain_slope ou outlet_head)")
        if lateral_gradient == "outlet_head" and lateral_flow != "saturated_thickness":
            raise ValueError("column.slice_lateral_gradient = outlet_head demande column.slice_lateral_flow = saturated_thickness")
        saturated_flow = lateral_flow == "saturated_thickness"
        if settings.get("column.slice_transmissivity_below_bed") and not saturated_flow:
            raise ValueError("column.slice_transmissivity_below_bed demande column.slice_lateral_flow = saturated_thickness")
        if saturated_flow:
            # Zone saturee au-dessus de l'exutoire (audit du 2026-12-01, defauts 2 et 6). Profondeurs sous la surface (m), (M, N).
            _i = torch.arange(n, device=theta1.device, dtype=theta1.dtype)
            sl_top = z1[:, None] + _i[None, :] * dz[:, None]
            base = z1 + z2 + z3
            _sin = torch.sin(torch.atan(p["slope"])).to(theta1)
            if lateral_gradient == "outlet_head":
                # Exutoire du versant : le lit, ou le pied du substratum s'il est plus haut que le lit (substratum parallele au terrain, descendu de (L / 2) sin(beta) sous la base moyenne).
                outlet = base + 0.5 * length * _sin
                if bed is not None:
                    outlet = torch.minimum(bed.to(theta1), outlet)
                head_gap = torch.clamp(outlet - base, min=0.0)
                slope_term = torch.zeros_like(_sin)
            else:
                outlet = bed.to(theta1) if bed is not None else base
                head_gap = torch.zeros_like(base)
                slope_term = _sin
            # Part de chaque tranche au-dessus de l'exutoire (m).
            reach_above = torch.clamp(torch.minimum(outlet[:, None] - sl_top, dz[:, None]), min=0.0)
            cl_sat = (factor / length)[:, None].expand(-1, n)
            # Transmissivite (column.slice_transmissivity_below_bed) : toute l'epaisseur saturee, sous le lit comprise, sous la charge de la nappe au-dessus du lit (Hooghoudt 1940).
            below_bed = bool(settings.get("column.slice_transmissivity_below_bed"))
            decay = p.get("conductivity_decay_length_m")
            if below_bed and lateral_gradient != "outlet_head":
                raise ValueError("column.slice_transmissivity_below_bed demande column.slice_lateral_gradient = outlet_head")

        if p.get("conductivity_decay_length_m") is not None and not saturated_flow:
            raise ValueError("column.conductivity_decay sous column.deep_slices demande column.slice_lateral_flow = saturated_thickness")
        ks_profile = None
        if saturated_flow and decay is not None:
            # K(d) = K_s exp(-d / e), d la profondeur sous le sommet des tranches : conductivite verticale au centre de la tranche, transmissivite laterale integree plus bas.
            e = decay.to(theta1)[:, None]
            ks_profile = torch.exp(-(_i[None, :] + 0.5) * dz[:, None] / e)
            top_share = torch.exp(-_i[None, :] * dz[:, None] / e)
        law = SliceLaw(settings.get("column.slice_retention"), p["thetas3"], p["theta_r3"], p["vg_alpha3"], p["vg_n3"], p["ks3"], settings.get("column.slice_air_entry_m"), settings.get("column.slice_specific_storage_per_m"), ks_profile=ks_profile)
        lateral_ks = p["ks3"][:, None] if ks_profile is not None else law.ks
        rule = settings.get("column.interlayer_conductivity")
        k1f = lambda t: vg_K(t, ths1, ks1, p["vg_n1"], p["theta_r1"])
        p1f = lambda t: vg_psi(t, ths1, p["vg_n1"], p["theta_r1"], p["vg_alpha1"])
        sin_slope = torch.sin(torch.atan(p["slope"]))
        e1 = etr1_mm / 1000.0 / DT_H
        es = etr_slices_mm / 1000.0 / DT_H
        dt = DT_H / self.n_substep
        idx = torch.arange(n, device=theta1.device)
        eye = torch.eye(n + 1, dtype=theta1.dtype, device=theta1.device)

        def linearize(t1, s, law):
            """Taux F de chaque compartiment (1/h), matrice M = I - dt A (A jacobienne détachée), sorties latérales et leur dérivée, au point (t1, s)."""
            k1, dk1 = _value_and_slope(k1f, t1)
            ps1, dp1 = _value_and_slope(p1f, t1)
            k1 = k1f(t1)
            ps1 = p1f(t1)
            ks_, dks = _value_and_slope(law.k, s)
            _, dps = _value_and_slope(law.psi, s)
            ks_ = law.k(s)
            ps = law.psi(s)

            # Echanges verticaux (positifs vers le bas).
            k01, w01a, w01b = _interface(k1, ks_[:, 0], rule)
            g01 = 2.0 * (ps[:, 0] - ps1) / (z1 + dz) + 1.0
            q01 = k01 * g01 * throttle1
            kin, wa, wb = _interface(ks_[:, :-1], ks_[:, 1:], rule)
            gin = (ps[:, 1:] - ps[:, :-1]) / dz[:, None] + 1.0
            qin = kin * gin * throttle[:, :-1]
            # Ecoulement lateral de Dupuit-Forchheimer par tranche.
            if saturated_flow:
                # Epaisseur saturee de chaque tranche au-dessus de l'exutoire : la surface de pression nulle est au centre de la tranche plus sa
                # succion (equilibre hydrostatique dans la tranche), donc la part non saturee depuis le sommet vaut max(dz / 2 + psi, 0).
                wf = lambda x: torch.clamp(reach_above - torch.clamp(0.5 * dz[:, None] + law.psi(x), min=0.0), min=0.0)
                _, dw = _value_and_slope(wf, s)
                w = wf(s)
                h = w.sum(1) + head_gap
                G = slope_term + 2.0 * h / length
                if below_bed or ks_profile is not None:
                    # Epaisseur qui conduit : toute l'epaisseur saturee de la tranche, ou sa part au-dessus de l'exutoire ; sous une conductivite
                    # decroissante, transmissivite rapportee a K_s, integrale de exp(-d / e) entre la nappe et le bas de cette epaisseur.
                    reach = dz[:, None] if below_bed else reach_above
                    dry = lambda x: torch.clamp(0.5 * dz[:, None] + law.psi(x), min=0.0)
                    if ks_profile is None:
                        tf = lambda x: torch.clamp(reach - dry(x), min=0.0)
                    else:
                        tf = lambda x: top_share * e * torch.clamp(torch.exp(-dry(x) / e) - torch.exp(-reach / e), min=0.0)
                    _, dtw = _value_and_slope(tf, s)
                    tw = tf(s)
                else:
                    dtw, tw = dw, w
                lat = cl_sat * lateral_ks * tw * G[:, None] * throttle
            elif bed is None:
                h = (ks_ * dz[:, None]).sum(1) / torch.clamp(law.ks[:, 0], min=1e-30)
                G = sin_slope + 2.0 * h / length
                cl = factor * dz / length
                lat = cl[:, None] * ks_ * G[:, None] * throttle
            else:
                # Lit de la riviere : seule la part de chaque tranche au-dessus du lit s'ecoule, sous la charge de la nappe au-dessus du lit.
                h = (ks_ * above).sum(1) / torch.clamp(law.ks[:, 0], min=1e-30)
                G = sin_slope + 2.0 * h / length
                lat = cl_bed * ks_ * G[:, None] * throttle

            q_top = torch.cat([q01[:, None], qin], 1)  # flux entrant par le haut de chaque tranche
            q_bot = torch.cat([qin, torch.zeros_like(q01)[:, None]], 1)  # flux sortant par le bas (base fermee)
            f1 = (pinf - q01 - e1) / z1
            fs = (q_top - q_bot - lat - es) / dz[:, None]

            with torch.no_grad():
                # Jacobienne exacte, assemblee depuis les derivees des lois.
                A = torch.zeros(t1.shape[0], n + 1, n + 1, dtype=t1.dtype, device=t1.device)
                c01 = 2.0 / (z1 + dz)
                d01_1 = throttle1 * (w01a * dk1 * g01 - k01 * c01 * dp1)
                d01_s = throttle1 * (w01b * dks[:, 0] * g01 + k01 * c01 * dps[:, 0])
                A[:, 0, 0] = -d01_1 / z1
                A[:, 0, 1] = -d01_s / z1
                A[:, 1, 0] += d01_1 / dz
                A[:, 1, 1] += d01_s / dz
                th = throttle[:, :-1]
                dq_a = th * (wa * dks[:, :-1] * gin - kin * dps[:, :-1] / dz[:, None])  # d qin / d theta_i (tranche du dessus)
                dq_b = th * (wb * dks[:, 1:] * gin + kin * dps[:, 1:] / dz[:, None])  # d qin / d theta_i+1
                r = idx[:-1] + 1
                A[:, r, r] -= dq_a / dz[:, None]
                A[:, r, r + 1] -= dq_b / dz[:, None]
                A[:, r + 1, r] += dq_a / dz[:, None]
                A[:, r + 1, r + 1] += dq_b / dz[:, None]
                # Lateral : d lat_i / d theta_j = cl tau_i [delta_ij K_i' G + K_i (2 / L) dz K_j' / K_s].
                if saturated_flow:
                    dlat = ((cl_sat * lateral_ks * throttle)[:, :, None]) * (torch.diag_embed(dtw * G[:, None]) + tw.detach()[:, :, None] * (2.0 / length)[:, None, None] * dw[:, None, :])
                elif bed is None:
                    dh = dz[:, None] * dks / torch.clamp(law.ks, min=1e-30)
                    dlat = (cl[:, None, None] * throttle[:, :, None]) * (torch.diag_embed(dks * G[:, None]) + ks_.detach()[:, :, None] * (2.0 / length)[:, None, None] * dh[:, None, :])
                else:
                    dh = above * dks / torch.clamp(law.ks, min=1e-30)
                    dlat = (cl_bed[:, :, None] * throttle[:, :, None]) * (torch.diag_embed(dks * G[:, None]) + ks_.detach()[:, :, None] * (2.0 / length)[:, None, None] * dh[:, None, :])
                A[:, 1:, 1:] -= dlat / dz[:, None, None]
                A = torch.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
                M = eye.expand_as(A) - dt * A
            F = torch.cat([f1[:, None], fs], 1)
            return F, M, lat, dlat

        compact = bool(settings.get("column.slices_compact_solver"))
        raw_linearize = linearize

        def newton_step(x, x0, law, ths):
            """Une iteration de Newton : linearisation, resolution et arret a la saturation, en un seul bloc compilable."""
            F_, M_, _, _ = raw_linearize(x[:, 0], x[:, 1:], law)
            x_new = x + solve_small(M_, F_ * dt - (x - x0))
            out = torch.where((x < ths) & (x_new > ths), ths, x_new)
            return out, (out - x).abs().max()

        if settings.get("column.compile_slices"):
            linearize = torch.compile(linearize, dynamic=False)
            newton_step = torch.compile(newton_step, dynamic=False)
        scheme = settings.get("column.slices_saturation_scheme")
        if scheme not in ("linear", "newton"):
            raise ValueError(f"column.slices_saturation_scheme inconnu : {scheme!r} (attendu linear ou newton)")
        n_newton = int(settings.get("column.slices_newton_iterations")) if scheme == "newton" else 0
        if scheme == "newton" and n_newton < 1:
            raise ValueError("column.slices_newton_iterations doit valoir au moins 1 sous column.slices_saturation_scheme = 'newton'")
        # Arret sur la convergence (column.slices_newton_tolerance, R704) ; absent, nombre fixe d'iterations.
        newton_tol = settings.get("column.slices_newton_tolerance") if n_newton else None
        if newton_tol is not None and not float(newton_tol) > 0.0:
            raise ValueError(f"column.slices_newton_tolerance doit etre positive : {newton_tol}")
        law_sat = SliceLaw(law.kind, p["thetas3"], p["theta_r3"], p["vg_alpha3"], p["vg_n3"], p["ks3"], settings.get("column.slice_air_entry_m"), settings.get("column.slice_specific_storage_per_m"), pressured_at_saturation=True, ks_profile=ks_profile) if n_newton else law
        ths_all = torch.cat([ths1[:, None], law.thetas.expand(-1, n)], 1)

        t1, s = theta1, slices
        lruis = torch.zeros_like(t1)
        lhyp = torch.zeros_like(t1)
        omega_tol = 1e-4  # meme tolerance que la porte de saturation de la couche 1 du clone
        rain_hours = settings.get("column.slice_rain_duration_hours")
        if rain_hours is not None and not 0.0 < float(rain_hours) <= DT_H:
            raise ValueError(f"column.slice_rain_duration_hours doit etre dans ]0, {DT_H}] h, pas {rain_hours}")
        prec_day = prec
        for _k in range(self.n_substep):
            if rain_hours is not None:
                # Pluie du jour tombee pendant ses rain_hours premieres heures, a l'intensite apport / rain_hours (m/h) ; part du sous-pas mouillee.
                wet = min(max(min((_k + 1) * dt, float(rain_hours)) - _k * dt, 0.0), dt) / dt
                prec = prec_day * (DT_H / float(rain_hours)) * wet
            else:
                prec = prec_day
            omega1_sat = t1 >= (ths1 - omega_tol)
            runoff_sat = torch.zeros_like(prec)
            if sub_b is not None:
                # Part saturee au debut du sous-pas ; l'amortissement 1 + dt P f' / z1 est l'ecriture lineairement implicite du meme flux.
                _se = torch.clamp(t1 / torch.clamp(ths1, min=1e-6), 1e-6, 1.0)
                _f = _se ** sub_b
                _df = sub_b * _se ** (sub_b - 1.0) / torch.clamp(ths1, min=1e-6)
                _share = (1.0 - _f) * (1.0 - sub_imp)
                _through = prec * _share / (1.0 + dt * prec * (1.0 - sub_imp) * _df / z1)
                runoff_sat = prec - _through
                prec = _through
            if self.frozen_gate_continuous:
                infil_cap = torch.minimum(prec, ks1 * (1.0 - gate_amp * froz_frac * frozen.to(froz_frac.dtype)))
                pinf = torch.where(omega1_sat, torch.zeros_like(prec), infil_cap)
            else:
                pinf = torch.where(frozen | omega1_sat, torch.zeros_like(prec), torch.minimum(prec, ks1))
            ruis_rate = torch.clamp(prec - pinf, min=0.0) + runoff_sat

            if n_newton:
                # Euler implicite resolu par Newton, residu x - x_n - dt F(x) ecrit sur la teneur en eau elle-meme (forme mixte de Celia,
                # Bouloutas et Zarba 1990), donc conservatif a chaque itere. Iterations sans gradient, jacobienne recalculee a chaque
                # itere ; un itere qui franchit la saturation par le bas s'y arrete, et la jacobienne y est prise du cote sous pression
                # (changement de variable primaire, Forsyth, Wu et Pruess 1995). Puis un dernier pas differentiable depuis l'itere
                # detache : sa derivee par rapport a l'etat de depart vaut (I - dt A)^-1, celle du theoreme des fonctions implicites.
                with torch.no_grad():
                    x0 = torch.cat([t1[:, None], s], 1)
                    x = x0
                    for _it in range(n_newton):
                        if compact:
                            x, change = newton_step(x, x0, law_sat, ths_all)
                            if newton_tol is not None and float(change) < float(newton_tol):
                                break
                            continue
                        F_, M_, _, _ = linearize(x[:, 0], x[:, 1:], law_sat)
                        x_new = x + torch.linalg.solve(M_, (F_ * dt - (x - x0))[:, :, None])[:, :, 0]
                        x_prev = x
                        x = torch.where((x < ths_all) & (x_new > ths_all), ths_all, x_new)
                        if newton_tol is not None and float((x - x_prev).abs().max()) < float(newton_tol):
                            break
                F, M, lat, dlat = linearize(x[:, 0], x[:, 1:], law_sat)
                _rhs = F * dt - (x - torch.cat([t1[:, None], s], 1))
                # Sous gradient, la resolution generale garde sa derivee implicite ; sans gradient, l'elimination directe suffit.
                d = solve_small(M, _rhs) if compact and not torch.is_grad_enabled() else torch.linalg.solve(M, _rhs[:, :, None])[:, :, 0]
                t1 = x[:, 0] + d[:, 0]
                s = x[:, 1:] + d[:, 1:]
            else:
                F, M, lat, dlat = linearize(t1, s, law)
                d = torch.linalg.solve(M, (F * dt)[:, :, None])[:, :, 0]
                t1 = t1 + d[:, 0]
                s = s + d[:, 1:]
            # Sorties laterales au point linearise : exactement l'eau que le pas a retiree. La conductivite ne depasse pas K_s : la part de
            # l'increment qui porterait une tranche au-dela de la saturation (eau qui debordera) n'augmente pas l'ecoulement lateral ; cette
            # part de sortie est rendue a la tranche, que la cascade fait ensuite deborder, et le bilan reste ferme.
            d_s = d[:, 1:]
            d_cap = torch.minimum(d_s, torch.clamp(law.thetas - (s - d_s), min=0.0))
            over = torch.bmm(dlat, (d_s - d_cap)[:, :, None])[:, :, 0]
            lat_lin = lat + torch.bmm(dlat, d_s[:, :, None])[:, :, 0] - over
            s = s + over * dt / dz[:, None]
            if saturated_flow:
                # L'epaisseur saturee a une derivee raide (1 / S_s sous pression) et s'annule par une borne : la sortie linearisee peut devenir
                # negative, eau donnee a la tranche par la linearisation. Une tranche ne recoit pas d'eau de la riviere : la part negative est
                # reprise a la tranche, et le bilan reste ferme (sans cette reprise la production, bornee a zero, perdait 0,43 mm le premier jour
                # d'un loam sableux sature).
                neg = torch.clamp(-lat_lin, min=0.0)
                lat_lin = lat_lin + neg
                s = s - neg * dt / dz[:, None]
            lhyp = lhyp + lat_lin.sum(1) * dt
            lruis = lruis + ruis_rate * dt

            s, t1, ov1 = self._cascade(t1, s, ths1, law.thetas, z1, dz)
            lruis = lruis + ov1 * z1

        lprec = apport_total_mm / 1000.0
        leau = torch.clamp((apport_total_mm - (etp_mm if etp_water_mm is None else etp_water_mm)) / 1000.0, min=0.0)
        lruis = lruis + runoff_before / 1000.0
        prod_surf = lruis * fsa + leau * fse + lprec * fsi
        prod_hypo = lhyp * fsa
        prod_base = torch.zeros_like(prod_hypo)
        recharge = coef_rech * (prod_hypo + prod_base)
        prod_hypo = prod_hypo - prod_hypo * coef_rech
        diag = dict(sat_t1=t1 / (ths1 + 1e-9), temps_non_traite=torch.zeros_like(t1), evap_eau_mm=(lprec - leau) * fse * 1000.0, ruiss_eau_mm=leau * fse * 1000.0, ruiss_declare_mm=torch.zeros_like(t1), slice_saturated=(s >= law.thetas).to(s.dtype).sum(1))
        return (torch.clamp(prod_surf, min=0.0) * 1000.0, torch.clamp(prod_hypo, min=0.0) * 1000.0, prod_base * 1000.0, recharge * 1000.0, t1, s, diag)

    @staticmethod
    def _cascade(t1: Tensor, s: Tensor, ths1: Tensor, ths: Tensor, z1: Tensor, dz: Tensor):
        """Debordement de la couche 1 vers les tranches qui ont de la place, puis ruissellement ; negativite refoulee depuis le dessous. Les tranches ne debordent pas : au-dela de la saturation leur eau est sous pression et remonte par Darcy."""
        n = s.shape[1]
        cols = [s[:, i] for i in range(n)]
        thc = ths[:, 0]
        ex1 = torch.clamp(t1 - ths1, min=0.0) * z1
        t1 = t1 - ex1 / z1
        for i in range(n):
            room = torch.clamp(thc - cols[i], min=0.0) * dz
            put = torch.minimum(ex1, room)
            cols[i] = cols[i] + put / dz
            ex1 = ex1 - put
        ov1 = ex1 / z1
        neg = torch.clamp(-t1, min=0.0)
        t1 = t1 + neg
        cols[0] = cols[0] - neg * z1 / dz
        for i in range(n - 1):
            neg = torch.clamp(-cols[i], min=0.0)
            cols[i] = cols[i] + neg
            cols[i + 1] = cols[i + 1] - neg
        cols[n - 1] = torch.clamp(cols[n - 1], min=0.0)
        return torch.stack(cols, 1), t1, ov1
