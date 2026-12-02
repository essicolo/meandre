"""Clone FIDÈLE du modèle de température du sol / gel RANKINEN d'Hydrotel, porté
ligne-à-ligne du C++ (source/rankinen.cpp), vectorisé sur les nœuds,
différentiable. Sous-projet PROPRE.

RANKINEN (Rankinen et al. 2004) : profil de température du sol discrétisé
(intervalle Δ, p.ex. 0.05 m, du sommet 0 à la base Z11+Z22+Z33). À chaque pas,
chaque nœud de profondeur relaxe vers la température de l'air à un taux atténué
en profondeur (∝ KT/(CA·(2z)²)), puis est amorti par l'isolation de la neige
(× exp(−FS·Ds), Ds = HAUTEUR du couvert nival en m). La profondeur de gel est la
profondeur où T franchit le seuil de gel (interpolée linéairement).

PAS de couplage entre nœuds de profondeur (relaxation indépendante vers Tair), ce
qui rend le profil trivialement vectorisable. Équations 1-2 : rankinen.cpp:241-246.

NB : Hydrotel SLSO/DELISLE ne l'activent pas par défaut (TEMPERATURE DU SOL vide).
Cloné pour une intégration CORRECTE du gel dans méandre (le frost.py historique
de méandre était problématique).
"""
from __future__ import annotations
import math

import torch
from torch import Tensor

from meandre.utils import settings


LATENT_HEAT_J_PER_KG = 3.34e5  # chaleur latente de fusion de la glace
WATER_DENSITY_KG_PER_M3 = 1000.0


def liquid_fraction(temperature: Tensor, range_c: float) -> Tensor:
    """Part liquide de l'eau du sol à une température donnée (°C), sans dimension, entre 0 et 1.

    Courbe caractéristique de gel linéaire : toute l'eau est liquide à 0 °C et au-dessus, toute est gelée à −range_c et au-dessous (`column.frost_latent_range_c`). Le seuil de gel d'Hydrotel, −0,5 °C, est le milieu de la plage par défaut de 1 °C : un nœud à −0,5 °C est à moitié gelé.
    """
    return torch.clamp((temperature + range_c) / range_c, 0.0, 1.0)


def frozen_share(profile: Tensor, dz: float, top_m: Tensor, bottom_m: Tensor, range_c: float | None = None) -> Tensor:
    """Part gelée de l'eau d'une couche de sol, moyenne sur son épaisseur, sans dimension, entre 0 et 1.

    INTERFACE DONNÉE AU SOL À TRANCHES (2026-12-01, R700). `profile` (n_nodes, n_depth) est le profil de température du sol (°C) aux profondeurs i·dz ; `top_m` et `bottom_m` (n_nodes,) ou (n_nodes, K) sont le sommet et la base de chaque couche, en mètres sous la surface. Chaque nœud du profil représente la cellule [(i − ½) dz, (i + ½) dz] (la première commence à 0) ; la part gelée d'un nœud vaut 1 − liquid_fraction(T, range_c), et la part d'une couche est l'intégrale de cette part sur la couche divisée par son épaisseur. Une couche qui descend sous le profil prend la valeur du dernier nœud.

    La part se lit sur la température de chaque profondeur, non sur la profondeur du nœud gelé le plus profond : au dégel par le haut, une couche de surface revenue au-dessus de 0 °C a une part nulle même si un nœud plus bas reste gelé. range_c absent : `column.frost_latent_range_c`.
    """
    rng = float(settings.get("column.frost_latent_range_c")) if range_c is None else float(range_c)
    ice = 1.0 - liquid_fraction(profile, rng)  # (n_nodes, n_depth)
    n_depth = profile.shape[1]
    # Intégrale cumulée de la part gelée aux bords des cellules : bord j + 1 à (j + ½) dz, I(0) = 0.
    lengths = torch.full((n_depth,), dz, dtype=profile.dtype, device=profile.device)
    lengths[0] = 0.5 * dz
    cumulative = torch.cat([torch.zeros_like(ice[:, :1]), torch.cumsum(ice * lengths, dim=1)], dim=1)  # (n_nodes, n_depth + 1)
    edges = torch.cat([torch.zeros(1, dtype=profile.dtype, device=profile.device), (torch.arange(n_depth, dtype=profile.dtype, device=profile.device) + 0.5) * dz])
    bottom_edge = float(edges[-1])

    def integral(z: Tensor) -> Tensor:
        squeeze = z.dim() == 1
        zz = (z[:, None] if squeeze else z).to(profile.dtype).expand(profile.shape[0], -1)
        inside = torch.clamp(zz, min=0.0, max=bottom_edge)
        # Cellule qui contient z : edges[j] <= z < edges[j + 1].
        j = torch.clamp(torch.searchsorted(edges.contiguous(), inside.contiguous(), right=True) - 1, 0, n_depth - 1)
        value = torch.gather(cumulative, 1, j) + torch.gather(ice, 1, j) * (inside - edges[j])
        # Sous le profil : la part du dernier nœud.
        value = value + ice[:, -1:] * torch.clamp(zz - bottom_edge, min=0.0)
        return value[:, 0] if squeeze else value

    thickness = torch.clamp(bottom_m - top_m, min=1e-9)
    return torch.clamp((integral(bottom_m) - integral(top_m)) / thickness, 0.0, 1.0)


def n_intervalles(profondeur_totale: float, intervalle: float) -> int:
    """Nombre de nœuds du profil (rankinen.cpp:100-107)."""
    n = int(profondeur_totale / intervalle)
    frac = profondeur_totale / intervalle - n
    return n + (2 if frac > 0.0 else 1)


class Rankinen(torch.nn.Module):
    """Profil de température du sol RANKINEN, gel en sortie. Vectorisé sur les
    nœuds ; le profil de profondeur est un axe (n_nodes, n_depth)."""

    def __init__(self, intervalle=0.05, temp_ini_base=4.0, seuil_gel=-0.5, fs=2.35,
                 kt=0.8, cs=1.0e6, cice=4.0e6, pas_de_temps=24):
        super().__init__()
        self.dz = intervalle
        self.temp_ini_base = temp_ini_base
        self.seuil_gel = seuil_gel
        self.fs = fs
        self.kt = kt
        self.cs = cs
        self.cice = cice
        self.dt = pas_de_temps * 3600.0

    def init_profil(self, tmin, tmax, snow_depth_m, n_depth):
        """Profil initial linéaire (rankinen.cpp:168-193) : de la surface fB
        (Tair amortie par la neige) à la base temp_ini_base, sur la profondeur."""
        tair = (tmin + tmax) / 2.0
        fB = torch.where(snow_depth_m != 0.0, tair * torch.exp(-self.fs * snow_depth_m), tair)
        prof_tot = (n_depth - 1) * self.dz
        fM = (self.temp_ini_base - fB) / prof_tot                  # (n_nodes,)
        depths = torch.arange(n_depth, dtype=tair.dtype, device=tair.device) * self.dz  # (n_depth,)
        return fM[:, None] * depths[None, :] + fB[:, None]         # (n_nodes, n_depth)

    def forward(self, tmin, tmax, snow_depth_m, profil, z11, z22, z33,
                alpha=None, fs=None, water_content=None):
        """Un pas de temps. tmin/tmax [°C], snow_depth_m = hauteur couvert nival [m],
        profil (n_nodes, n_depth) = température aux profondeurs i·Δ. z11/z22/z33 :
        épaisseurs des couches.

        alpha / fs : DIFFUSIVITÉ THERMIQUE APPARENTE par nœud (m2/s) et amortissement
        nival (1/m). Absentes, on retombe sur les scalaires du C++, qui est le clone
        fidèle. Le gel doit dépendre du SOL et pas seulement de l'air : avec des
        scalaires uniformes, une argile saturée et un sable sec gèlent identiquement
        (remarque d'Essi, 2026-08-27).

        UNE diffusivité et non un couple conductivité/capacité : la relaxation ne dépend
        du sol que par leur RAPPORT. Exposer les deux créait une redondance que le champ
        a exploitée, apprenant un couple anti-corrélé à -0.920 d'un nœud à l'autre, ce
        qui est thermodynamiquement impossible puisque les deux croissent avec la teneur
        en eau. Le modèle ne trichait pas, il tirait sur une paramétrisation mal posée.
        water_content (n_nodes, n_depth) : teneur en eau volumique du sol à chaque profondeur du profil, lue par le schéma conduction quand `column.frost_latent_heat` est posé (chaleur latente du gel de cette eau).
        Retourne (profil_new, profondeur_gel_cm)."""
        tair = (tmin + tmax) / 2.0
        _fs = self.fs if fs is None else fs
        damp = torch.exp(-_fs * snow_depth_m)                      # (n_nodes,)
        n_depth = profil.shape[1]
        # diffusivité apparente : conductivité sur capacité totale (sol + glace, cette
        # dernière portant la chaleur latente de changement de phase).
        _al = (self.kt / (self.cs + self.cice)) if alpha is None else alpha

        # surface (index 0) : eq2 à profondeur 0 (rankinen.cpp:214-217)
        surf = torch.where(snow_depth_m != 0.0, tair * damp, tair)
        # nœuds de profondeur 1..n_depth-1 : VECTORISÉS sur l'axe profondeur (pas
        # de couplage entre nœuds, cf docstring) — remplace la boucle Python+stack.
        zs = torch.arange(1, n_depth, dtype=tair.dtype, device=tair.device) * self.dz  # (n_depth-1,)
        # rate devient (n_nodes, n_depth-1) des que alpha est un champ : la diffusion
        # thermique est alors PROPRE A CHAQUE TRONCON, ce qui est tout l'objet de la
        # correction.
        _a = _al[:, None] if torch.is_tensor(_al) and _al.ndim else _al
        rate = self.dt * _a / ((2.0 * zs[None, :]) ** 2)
        t_prev = profil[:, 1:]                                    # (n_nodes, n_depth-1)
        _scheme = settings.get("column.frost_scheme")
        if _scheme == "conduction":
            profil_new = self._conduction(tair, snow_depth_m, profil, _al, water_content)
            return profil_new, self._frost_depth_cm(profil_new, tair)
        if _scheme == "relaxed":
            # Taux exact : la temperature reste entre sa valeur de la veille et celle de l'air, pour toute
            # diffusivite. L'amortissement nival porte sur l'echange : sous la neige le sol garde sa chaleur.
            deep = t_prev + (-torch.expm1(-rate)) * damp[:, None] * (tair[:, None] - t_prev)
        else:
            fT = t_prev + rate * (tair[:, None] - t_prev)             # eq1 relaxation
            deep = fT * damp[:, None]                                 # eq2 amortissement neige
        profil_new = torch.cat([surf[:, None], deep], dim=1)     # (n_nodes, n_depth)

        return profil_new, self._frost_depth_cm(profil_new, tair)

    def _conduction(self, tair, snow_depth_m, profil, alpha, water_content=None):
        """Un pas de l'équation de la chaleur ∂T/∂t = α ∂²T/∂z² sur le profil, schéma d'Euler implicite (stable pour tout α).

        Unités : α en m²/s, pas en s, Δz en m ; r = α Δt / Δz² est sans dimension. α est la diffusivité apparente du champ
        (conductivité sur capacité du sol et de la glace, chaleur latente comprise), la même que celle des autres schémas.
        Surface : le flux traverse la neige puis le premier intervalle de sol, λ_neige (T_air − T_0) / hauteur = λ_sol (T_0 − T_1) / Δz,
        d'où T_0 = w T_air + (1 − w) T_1 avec w = λ_neige Δz / (λ_neige Δz + λ_sol hauteur) ; sans neige w = 1 et T_0 = T_air.
        Base : flux vers un sol profond à température constante, à la distance L = √(2 α / ω) sous le profil, ω la pulsation annuelle
        (profondeur d'amortissement de l'onde annuelle, fermeture de type force-rappel).

        CHALEUR LATENTE EXPLICITE (`column.frost_latent_heat`, 2026-12-01, R700). La diffusivité apparente répartit la chaleur latente
        sur toutes les températures, si bien que le front de gel d'un sol nu va 13 à 48 % plus loin que la solution exacte de Neumann
        (Stefan à deux phases) pour une teneur en eau de 0,15 à 0,30. Avec le réglage, la conductivité reste λ = α (c_s + c_glace), la
        même que sans lui, mais la capacité est la capacité sensible c_s et le gel de l'eau θ du nœud absorbe ou libère L ρ_w θ, J/m³,
        sur la plage [−column.frost_latent_range_c, 0] °C. En unités de température, enthalpie h(T) = T + B f(T), B = L ρ_w θ / c_s,
        f la part liquide. Le pas implicite se résout sur l'enthalpie par la méthode de la corde (capacité c_i = Δh / ΔT, recalculée
        column.frost_latent_iterations fois), et la température finale se tire de l'enthalpie conservée, h⁻¹ étant explicite.
        """
        al = alpha if torch.is_tensor(alpha) else torch.full_like(tair, float(alpha))
        al = al.expand_as(tair) if al.ndim == 0 else al
        latent = bool(settings.get("column.frost_latent_heat"))
        r_deep_alpha = al
        if latent:
            if water_content is None:
                raise ValueError("column.frost_latent_heat demande la teneur en eau du sol à chaque profondeur du profil (water_content)")
            conductivity = al * (self.cs + self.cice)  # W/(m·K) ; vaut kt aux scalaires du C++
            ratio = settings.get("column.frost_snow_conductivity") / conductivity
            al = conductivity / self.cs  # diffusivité sensible
        else:
            ratio = settings.get("column.frost_snow_conductivity") / self.kt
        r = self.dt * al / (self.dz ** 2)
        w = ratio * self.dz / (ratio * self.dz + snow_depth_m)
        deep = settings.get("column.frost_deep_temperature")
        t_deep = self.temp_ini_base if deep is None else deep
        omega = 2.0 * math.pi / (365.25 * 86400.0)
        # Distance au sol profond : profondeur d'amortissement de l'onde annuelle, à la diffusivité apparente dans les deux cas.
        r_deep = r * self.dz / torch.sqrt(2.0 * r_deep_alpha / omega)
        old = profil[:, 1:]
        if not latent:
            return self._thomas(tair, w, r, r_deep, t_deep, old, torch.ones_like(old))
        rng = float(settings.get("column.frost_latent_range_c"))
        big_b = LATENT_HEAT_J_PER_KG * WATER_DENSITY_KG_PER_M3 * torch.clamp(water_content[:, 1:], min=0.0) / self.cs
        enthalpy = lambda t: t + big_b * liquid_fraction(t, rng)
        h_old = enthalpy(old)
        # Capacité de départ : la pente de h à la température de la veille (1 hors de la plage, 1 + B / plage dedans).
        inside = ((old > -rng) & (old < 0.0)).to(old.dtype)
        capacity = 1.0 + inside * big_b / rng
        for _ in range(int(settings.get("column.frost_latent_iterations"))):
            new = self._thomas(tair, w, r, r_deep, t_deep, old, capacity)[:, 1:]
            step = new - old
            moved = step.abs() > 1e-9
            chord = (enthalpy(new) - h_old) / torch.where(moved, step, torch.ones_like(step))
            capacity = torch.where(moved, chord, capacity)
        # Capacite detachee : c'est une linearisation, comme la jacobienne du Newton des tranches ; le pas final garde le gradient du
        # schema implicite. Sa derivee divisait l'arrondi de l'enthalpie par le carre d'un pas de quelques 1e-7 degres en simple precision
        # (sol en equilibre avec l'air) : gradient de la diffusivite du gel de -80 sur un debit qu'elle ne change pas (2026-12-02).
        capacity = capacity.detach()
        new = self._thomas(tair, w, r, r_deep, t_deep, old, capacity)[:, 1:]
        # Enthalpie conservée par le pas, puis température tirée de h⁻¹, linéaire par morceaux.
        h_new = h_old + capacity * (new - old)
        t_new = torch.where(h_new >= big_b, h_new - big_b, torch.where(h_new <= -rng, h_new, (h_new - big_b) * rng / (rng + big_b)))
        surface = w * tair + (1.0 - w) * t_new[:, 0]
        return torch.cat([surface[:, None], t_new], dim=1)

    def _thomas(self, tair, w, r, r_deep, t_deep, old, capacity):
        """Pas implicite c_i (T_i − T_i^veille) = r (T_{i−1} − 2 T_i + T_{i+1}) sur les nœuds 1 à n − 1, T_0 éliminée par la condition
        de surface et flux de base vers le sol profond ; algorithme de Thomas, vectorisé sur les nœuds. c_i = 1 redonne le schéma
        sans chaleur latente. Rend le profil complet, surface comprise."""
        n_depth = old.shape[1] + 1
        diag_first = capacity[:, 0] + 2.0 * r - r * (1.0 - w)
        rhs_first = capacity[:, 0] * old[:, 0] + r * w * tair
        diag_last = capacity[:, -1] + r + r_deep
        rhs_last = capacity[:, -1] * old[:, -1] + r_deep * t_deep
        c_prime, d_prime = [], []
        for i in range(1, n_depth):
            first, last = i == 1, i == n_depth - 1
            b = diag_first if first else (diag_last if last else capacity[:, i - 1] + 2.0 * r)
            d = rhs_first if first else (rhs_last if last else capacity[:, i - 1] * old[:, i - 1])
            if first:
                c_prime.append(-r / b)
                d_prime.append(d / b)
            else:
                denom = b + r * c_prime[-1]
                c_prime.append(-r / denom)
                d_prime.append((d + r * d_prime[-1]) / denom)
        values = [d_prime[-1]]
        for i in range(n_depth - 3, -1, -1):
            values.append(d_prime[i] - c_prime[i] * values[-1])
        values.reverse()
        surface = w * tair + (1.0 - w) * values[0]
        return torch.stack([surface] + values, dim=1)

    def _frost_depth_cm(self, profil_new, tair):
        """Profondeur de gel en cm : dernier indice où T ≤ seuil, interpolé (rankinen.cpp:253-269)."""
        n_depth = profil_new.shape[1]
        frozen = profil_new <= self.seuil_gel                     # (n_nodes, n_depth)
        depths = torch.arange(n_depth, dtype=tair.dtype, device=tair.device)
        idx_frozen = torch.where(frozen, depths[None, :], torch.full_like(profil_new, -1.0))
        last_frozen = idx_frozen.max(dim=1).values                # (n_nodes,) -1 si aucun
        prof_gel = torch.zeros_like(tair)
        has = last_frozen >= 0
        lf = last_frozen.clamp(min=0).long()
        fB = lf.to(tair.dtype) * self.dz
        is_last = lf == (n_depth - 1)
        # interpolation linéaire entre lf et lf+1 (sauf si dernier nœud)
        lf1 = (lf + 1).clamp(max=n_depth - 1)
        Tb = torch.gather(profil_new, 1, lf[:, None]).squeeze(1)
        Tb1 = torch.gather(profil_new, 1, lf1[:, None]).squeeze(1)
        # Plage de congelation (column.frost_freezing_range_c, °C) : l'eau du sol gele progressivement sous le seuil, le front n'est pas situe plus finement ; elle borne la derivee de la profondeur par dz / r, qui sinon croit comme 1 / (Tb1 - Tb) sur un profil isotherme (R661). Zero : le clone.
        gap = torch.clamp(Tb1 - Tb, min=settings.get("column.frost_freezing_range_c"))
        interp = (self.seuil_gel - Tb) * self.dz / (gap + 1e-12) + fB
        prof_gel = torch.where(has, torch.where(is_last, fB, interp), torch.zeros_like(tair))
        return prof_gel * 100.0
