"""Nappe libre : profondeur de la surface libre comme variable d'état.

Pourquoi cette pièce existe. L'aquifère restituant de la colonne est un réservoir linéaire
dont le stock se mesure en millimètres, sans surface libre. Trois conséquences mesurées le
2026-09-18 sur 118 puits du réseau de suivi. Son amplitude et son retard sont réglés par le
même coefficient, si bien qu'aucun réglage ne donne ensemble les 0,93 m de battement mesurés
et un maximum un mois après la fonte. Son stock en millimètres ne se compare aux mètres
mesurés dans un puits qu'à un facteur d'échelle libre, qui absorbe toute erreur de structure.
Et son flux ne peut pas s'inverser, donc une nappe peu profonde ne peut pas alimenter
l'évapotranspiration d'été, mécanisme qui creuse l'étiage réel.

La formulation ici tient ces trois points avec des paramètres qui ont chacun un sens
mesurable.

    S = Sy * (z_ref - z)        z profondeur de la surface libre sous le sol (m)
    dz/dt = -(R - Q_b - E) / Sy
    Q_b = K_b * (h / h_ref) ** n      h = max(z_riv - z, 0), charge au-dessus du lit
    E   = E_max * max(0, 1 - z / z_ext)

La porosité de drainage Sy convertit les millimètres en mètres : c'est elle qui rend la
simulation et le puits commensurables, et elle se prédit par la géologie du socle et les
dépôts de surface au lieu d'être un facteur d'échelle libre par puits.

L'exposant n vaut 2 par défaut, ce qui n'est pas un réglage : pour une nappe libre drainant
vers un cours d'eau, l'approximation de Dupuit-Boussinesq donne un débit proportionnel au
carré de la charge, et Wittenberg (1999) retrouve cet ordre sur des récessions observées.
n = 1 rend le réservoir linéaire, ce qui sert de cas de référence analytique.

L'extraction E suit la rampe linéaire du paquet d'évapotranspiration de MODFLOW : maximale
quand la surface libre affleure, nulle au-delà de la profondeur d'extinction z_ext.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class WaterTable(nn.Module):
    """Nappe libre différentiable, profondeur de la surface libre en variable d'état.

    Toutes les grandeurs sont en mètres et en jours. Les flux d'entrée et de sortie sont
    des hauteurs d'eau par jour rapportées à la surface du sol, non des volumes.
    """

    def __init__(self, n_substep: int = 8, exponent: float = 2.0) -> None:
        super().__init__()
        # Sous-pas internes. Le pas journalier suffit tant que le temps de réponse de la
        # nappe dépasse quelques jours, mais la loi non linéaire se raidit quand la charge
        # est forte : la convergence se VÉRIFIE au banc au lieu d'être supposée.
        self.n_substep = int(n_substep)
        self.exponent = float(exponent)

    def forward(self, z: Tensor, recharge: Tensor, sy: Tensor, k_b: Tensor, z_riv: Tensor,
                h_ref: Tensor, e_max: Tensor | None = None, z_ext: Tensor | None = None,
                withdrawal: Tensor | None = None, dt: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
        """Un pas de temps.

        Args:
            z: profondeur de la surface libre sous le sol (m), positive vers le bas.
            recharge: apport depuis la colonne au-dessus (m/j), positif vers le bas.
            sy: porosité de drainage (-), de 0,01 dans le roc fracturé à 0,30 dans les sables.
            k_b: débit de base quand la charge vaut h_ref (m/j).
            z_riv: profondeur du lit du cours d'eau sous le sol (m).
            h_ref: charge de référence (m), échelle de la loi stock-débit.
            e_max: évapotranspiration maximale depuis la zone saturée (m/j), None pour aucune.
            z_ext: profondeur d'extinction de cette évapotranspiration (m).
            prelevement: pompage net (m/j), positif quand on retire de l'eau.
            dt: durée du pas (j).

        Returns:
            z_new: profondeur mise à jour (m).
            q_base: débit de base moyen sur le pas (m/j).
            e_nappe: évapotranspiration prélevée sur la nappe, moyenne sur le pas (m/j).
        """
        from meandre.utils import settings
        sub_dt = dt / self.n_substep
        q_cumulative = torch.zeros_like(z)
        e_cumulative = torch.zeros_like(z)
        # Retroaction de transmissivite (2026-11-09) : quand la nappe remonte dans les horizons
        # permeables, un ecoulement lateral q0 exp(-z / m) s'ajoute a la loi de Boussinesq, rapide a
        # nappe haute et negligeable a nappe basse (forme exponentielle de TOPMODEL, Kendall et al.).
        tf_q0 = float(settings.get("groundwater.transmissivity_feedback_mm_per_day")) * 1e-3
        tf_m = float(settings.get("groundwater.transmissivity_decay_m"))
        # Echange souterrain (2026-11-09) : perte (positive) ou gain (negatif) constant de la nappe vers
        # un aquifere profond ou un bassin voisin, comme X2 de GR4J ; ne touche que le reservoir lent.
        exchange = float(settings.get("groundwater.exchange_mm_per_day")) * 1e-3
        for _ in range(self.n_substep):
            h = torch.clamp(z_riv - z, min=0.0)
            q = k_b * (h / h_ref).pow(self.exponent)
            if tf_q0 > 0.0:
                q = q + tf_q0 * torch.exp(-z / tf_m)
            if e_max is not None:
                e = e_max * torch.clamp(1.0 - z / z_ext, min=0.0, max=1.0)
            else:
                e = torch.zeros_like(z)
            output = q + e
            if exchange != 0.0:
                # une perte ne vide pas plus que la charge au-dessus du lit ; un gain est toujours possible
                output = output + (torch.where(h > 0, torch.full_like(z, exchange), torch.zeros_like(z)) if exchange > 0 else torch.full_like(z, exchange))
            if withdrawal is not None:
                output = output + withdrawal
            # La nappe ne peut pas rendre plus que ce qu'elle contient au-dessus du lit :
            # sans ce plafond une charge résiduelle produirait un débit à stock nul.
            z = z - (recharge - output) * sub_dt / sy
            # Nappe qui atteint la surface : l'excedent sort en debit de base (exfiltration) au lieu de disparaitre.
            # Borner z a zero sans le rendre detruisait de l'eau (corrige le 2026-11-18).
            exfiltration = torch.clamp(-z, min=0.0) * sy
            z = torch.clamp(z, min=0.0)
            q_cumulative = q_cumulative + q * sub_dt + exfiltration
            e_cumulative = e_cumulative + e * sub_dt
        return z, q_cumulative / dt, e_cumulative / dt

    @staticmethod
    def analytic_response(k: float, period: float = 365.25) -> tuple[float, float]:
        """Amplitude et retard d'un réservoir LINÉAIRE sous recharge sinusoïdale.

        Pour dS/dt = R0 (1 + a cos(wt)) - k S, la composante oscillante du stock a pour
        amplitude a R0 / sqrt(k^2 + w^2) et pour retard atan(w / k) / w. Les deux sont
        gouvernés par le même k : gagner de l'amplitude coûte du retard, exactement dans
        cette proportion. C'est la borne que la loi non linéaire doit franchir.

        Returns:
            gain: amplitude du stock par unité d'amplitude de recharge (jours).
            retard: décalage du maximum du stock sur celui de la recharge (jours).
        """
        import math

        w = 2.0 * math.pi / period
        return 1.0 / math.sqrt(k * k + w * w), math.atan2(w, k) / w


def capillary_rise(theta3: Tensor, distance: Tensor, thickness3: Tensor, thetas3: Tensor, theta_r3: Tensor, n3: Tensor,
                   alpha3: Tensor, ks3: Tensor, rule: str, dt: float = 1.0) -> Tensor:
    """Remontée capillaire stationnaire de la nappe vers le milieu de la couche 3 (`groundwater.capillary_rise = "darcy"`), en m par unité de surface de sol sur le pas.

    Darcy entre la nappe (pression nulle) et le milieu de la couche 3 (succion ψ₃ de van Genuchten), à la distance d (m) : q = K (ψ₃ / d − 1), positif vers le haut, à la manière de Gardner (1958). Le flux est nul par le signe quand ψ₃ ≤ d, c'est-à-dire quand la couche est plus humide que l'équilibre hydrostatique avec la nappe : le drainage vers le bas est l'affaire de la percolation. La conductivité d'interface entre le nœud de la couche 3 et la frange capillaire saturée se prend sur la courbe de la couche 3, K(ψ₃) d'un côté et K_sat de l'autre, combinées par la règle des couches du sol (`column.interlayer_conductivity`) ; sous suction_path, c'est la moyenne de K sur le chemin de succion de 0 à ψ₃, le potentiel de Kirchhoff de la solution exacte de Gardner.

    Le flux s'annule à l'équilibre ψ₃ = d ; le pas explicite ne le franchit pas : la remontée du pas est bornée par l'eau qui amène la couche à la teneur d'équilibre θ(ψ = d), la saturation quand la nappe atteint le milieu de la couche. Aucun seuil de teneur en eau ni profondeur d'extinction.

    Args:
        theta3: teneur en eau de la couche 3 (-).
        distance: distance verticale du milieu de la couche 3 à la nappe (m), positive quand la nappe est dessous.
        thickness3: épaisseur de la couche 3 (m).
        thetas3, theta_r3, n3, alpha3: porosité, teneur résiduelle, n et alpha (1/m) de van Genuchten de la couche 3.
        ks3: conductivité à saturation de la couche 3 (m/j).
        rule: règle de conductivité d'interface (max, harmonic, geometric, suction_path).
        dt: durée du pas (j).
    """
    from meandre.hydrotel.bv3c2 import (PATH_SUCTION_MIN_M, gauss_legendre, interlayer_conductivity, suction_path_conductivity, vg_K, vg_K_of_suction, vg_psi)
    from meandre.utils import settings

    psi3 = vg_psi(theta3, thetas3, n3, theta_r3, alpha3)
    if rule == "suction_path":
        k_of_psi = lambda s: vg_K_of_suction(s, ks3, n3, alpha3)
        k = suction_path_conductivity(psi3, torch.full_like(psi3, PATH_SUCTION_MIN_M), k_of_psi, k_of_psi, 0.5 * thickness3, torch.clamp(distance, min=0.0), gauss_legendre(settings.get("column.interlayer_path_points")), float(settings.get("column.interlayer_path_span")))
    else:
        k = interlayer_conductivity(vg_K(theta3, thetas3, ks3, n3, theta_r3), ks3, rule)
    below = distance > 0
    safe = torch.where(below, distance, torch.ones_like(distance))
    darcy = k * torch.clamp(psi3 / safe - 1.0, min=0.0) * dt
    # Teneur d'équilibre hydrostatique du milieu de la couche avec la nappe : θ(ψ = d), la saturation pour d ≤ 0.
    m3 = 1.0 - 1.0 / n3
    # Base 1 aux nœuds où la nappe atteint le milieu : 0 ** n aurait une dérivée en n infinie (0 × log 0).
    relative = (1.0 + (alpha3 * safe).pow(n3)).pow(-m3)
    equilibrium = torch.where(below, theta_r3 + (thetas3 - theta_r3) * relative, thetas3)
    deficit = torch.clamp(equilibrium - theta3, min=0.0) * thickness3
    return torch.where(below, torch.minimum(darcy, deficit), deficit)
