"""Spatial field network — NeRF-inspired MLP mapping coordinates to parameters.

Takes (lon, lat, territorial_features) per node and returns spatially continuous
hydrological parameter fields. No rasters, no UHRH boundaries — just a learned
field conditioned on meaningful hydrological descriptors.

Architecture: MLP with SiLU activations and skip connections.
    input = Fourier(lon, lat) + territorial_features
    -> Linear(in, 256) -> SiLU -> skip -> Linear(256, 256) -> SiLU
    -> Linear(256, n_params)
    -> Softplus/Sigmoid output constraints for physical plausibility
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import os
from dataclasses import fields as _dc_fields
import numpy as np
import torch

# Bornes du temps de transfert Muskingum (heures). Défaut historique [4, 48] avec init
# 24 ; le reglage routing.muskingum_k_hours (alias MEANDRE_KMUSK) permet de descendre au temps de parcours PHYSIQUE
# (~0.2-0.35 h mesuré par Manning sur troncon.trl). Voir le commentaire dans forward().
from meandre.utils import settings


def _kmusk():
    """(borne basse, borne haute, valeur initiale), relues a chaque usage : le module est importe
    avant que le pilote ne lise son fichier de configuration."""
    return settings.get("routing.muskingum_k_hours")
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from meandre.spatial.positional_encoding import FourierPositionalEncoding


# Recharge de reference (m/h). Le banc du 2026-08-19 place ce reglage a ~27 % du debit
# porte par la nappe, soit de l'ordre de 150 mm/an sur OUTV -- coherent avec les ordres
# de grandeur publies pour le Quebec meridional (100 a 400 mm/an selon les regions).
# Le debit SEUL prefere une recharge quasi nulle : c'est un arbitrage assume, pas un
# optimum de score (voir la note d'enjeu au registre).
KREC_REF = 2e-5
# PLAFOND DE PERCOLATION DU SUBSTRATUM (2026-09-20). Un millimetre par jour en reference,
# soit le milieu de la plage utile mesuree de 0,5 a 2 mm/j, qui correspond a un till silteux.
# C'est une propriete du DEPOT et du socle, non du sol : l'eau qui quitte le profil doit les
# traverser, et leur conductivite est de plusieurs ordres inferieure a celle du sol. Sortie du
# champ spatial parce que la texture du sol la predit : epreuve par transfert sur 95 stations
# et cinq territoires, +27 % contre le temoin sur l'indice d'ecoulement de base, la ou la
# geologie du socle ne donne que +3 %.
KSUB_REF = 1.0e-3 / 24.0

# BORNES DES SORTIES DU CHAMP (2026-10-01). Une seule table, declaree ici, que la section
# `[field.bounds]` du TOML remplace sortie par sortie (`field_bounds_from_toml`). Toutes les
# sorties sont bornees DOUCEMENT : sigmoide lineaire pour les grandeurs additives, sigmoide
# dans l'espace logarithmique pour les grandeurs log-normales (marquees "log"). Les huit
# sorties en exp(clamp()) collaient au plancher sans gradient (K_sat_2 a exp(-8) sur deux
# bassins, R252) : la borne capturait la sortie et masquait le defaut. Unites : celles du
# champ (K_sat en m/j, krec et k_sub en m/h, k_gw en 1/j, epaisseurs en m).
FIELD_BOUNDS = {
    "K_sat_1": (3.355e-4, 54.6, "log"), "K_sat_2": (3.355e-4, 54.6, "log"), "K_sat_3": (3.355e-4, 54.6, "log"),
    "porosity": (0.20, 0.60), "theta_fc_frac": (0.30, 0.85), "theta_wp_frac": (0.05, 0.60),
    "C_f": (0.5, 8.0), "T_melt": (-2.0, 3.0), "manning_n": (0.01, 0.20), "k_gw": (3.355e-4, 0.1353, "log"),
    "T_gw": (3.0, 13.0), "K_atm": (0.05, 0.55), "vg_n": (1.3, 2.7), "x_musk": (0.01, 0.49), "K_c": (0.3, 1.5),
    "Z1": (0.02, 0.40), "Z2": (0.30, 1.50), "Z3": (0.50, 4.00),
    "krec": (1e-7, 1e-4, "log"), "diff_gel": (4e-8, 2.2e-7), "fs_neige": (0.5, 6.0),
    "dT_canopee_feu": (0.0, 3.0), "dT_canopee_conif": (0.0, 3.0), "k_sub": (2e-6, 2e-3, "log"),
    # Sorties de la couche 3 par Darcy a parametres appris (2026-11-16) : conductivites verticale et
    # laterale en m/h, exposant de connectivite sans dimension. Plages tres larges, apprises en log10.
    "k_vert_3": (4.17e-7, 4.17e-2, "log10"), "k_lat_3": (4.17e-5, 41.7, "log10"), "c_conn_3": (1.0, 100.0, "log10"),
    "hillslope_factor": (1.0, 1000.0, "log10"),
    "K_aquifer": (0.01, 1000.0, "log10"),
    # Exposant de l'aire contributive par troncon (2026-11-25, R672), sans dimension, en log10 ; centre 8, l'exposant uniforme de la recette.
    "vsa_exponent": (2.0, 32.0, "log10"),
    # Facteur sur la profondeur du roc de la carte de Shangguan et al. (2017), par troncon (2026-11-27), sans dimension, en log10 ;
    # centre 1 ; bornes d'un facteur 4 de part et d'autre, l'ecart median entre la carte et l'epaisseur des depots du SIGEOM.
    "bedrock_depth_factor": (0.25, 4.0, "log10"),
    # Longueur de decroissance de la conductivite de la couche 3 avec la profondeur, par troncon (2026-11-28), en m, en log10 ; de 0,1 m
    # (transmissivite confinee au sommet de la couche) a 100 m, ordre des valeurs de Fan et al. (2013, 5 a 120 m) ou la couche est uniforme.
    "conductivity_decay_length": (0.1, 100.0, "log10"),
    # Epaisseur du roc fracture sous le profil, par troncon (2026-11-28), en m, en log10 ; centre 30 m, l'aquifere regional de roc
    # fracture des rapports PACES etant les trente a soixante premiers metres du roc.
    "rock_layer_thickness": (5.0, 100.0, "log10"),
    # Courbe de Mualem-van Genuchten parametree directement (column.vg_direct, 2026-11-30) : alpha en 1/m et n sans dimension, de la
    # couche 1 et du sol profond (couches 2 et 3, tranches), en log10. Plages publiees pour les sols mineraux : alpha de 0,5 (argile
    # limoneuse) a 15 1/m (sable), n de 1,1 a 3,0 (Carsel et Parrish 1988, tableau 2 ; les argiles a n = 1,09 sont bornees a 1,1).
    "vg_alpha_1": (0.5, 15.0, "log10"), "vg_n_1": (1.1, 3.0, "log10"),
    "vg_alpha_deep": (0.5, 15.0, "log10"), "vg_n_deep": (1.1, 3.0, "log10"),
    # Facteur sur la profondeur du lit de la riviere sous la surface, par troncon (2026-12-03), sans dimension, en log10 ; centre 0,1, minimum
    # de la perte au Saint-Laurent sud-ouest (R709). A 1, le lit est a la hauteur moyenne du versant au-dessus du drainage.
    "river_bed_factor": (0.01, 1.0, "log10"),
}
# PLANCHER ET PLAFOND DE SECURITE des sorties centrees sur un prior (etape 3, 2026-10-26) : la
# loi p = centre * exp(sigma * z) n'a pas de borne ; la penalite sur z tient le parametre pres
# de son prior, et ces limites n'arretent qu'une valeur physiquement absurde (porosite au-dela
# de 0,75, couche de dix metres). Cles : nom de la borne, sans la couche ; valeurs declarees dans
# [priors] (meandre/utils/settings.py). Couche 1 en horizon organique (R441) : porosite jusqu'a 0,95.
PRIOR_SAFETY_SETTINGS = {
    "porosity": "priors.safety_porosity", "theta_fc_frac": "priors.safety_theta_fc_frac", "theta_wp_frac": "priors.safety_theta_wp_frac",
    "K_sat_1": "priors.safety_K_sat", "K_sat_2": "priors.safety_K_sat", "K_sat_3": "priors.safety_K_sat",
    "Z2": "priors.safety_Z2", "Z3": "priors.safety_Z3", "porosity_1": "priors.safety_porosity_1",
    "k_sub": "priors.safety_k_sub",
}


def prior_safety(key: str, field_name: str) -> tuple[float, float]:
    """Plancher et plafond de securite d'une sortie sous prior : cle de la couche, sinon nom de la borne."""
    return tuple(settings.get(PRIOR_SAFETY_SETTINGS[key] if key in PRIOR_SAFETY_SETTINGS else PRIOR_SAFETY_SETTINGS[field_name]))


# Sorties de van Genuchten sous prior (column.vg_direct) : leur plancher et leur plafond de securite sont les bornes declarees de la
# sortie ([field.bounds]), et le centre y est ramene, pour qu'une seule declaration fixe la plage.
VG_DIRECT_FIELDS = ("vg_alpha_1", "vg_n_1", "vg_alpha_deep", "vg_n_deep")
PRIOR_KEYS = tuple(f"{f}_{l}" for f in ("porosity", "theta_fc_frac", "theta_wp_frac", "K_sat") for l in (1, 2, 3)) + ("Z2", "Z3", "k_sub") + VG_DIRECT_FIELDS

# ORDRE DES SORTIES DU CHAMP JUSQU'AU 2026-11-07, quarante-trois sorties. Les sorties ont ete ajoutees en fin de liste au fil du temps, si bien qu'un point de reprise plus ancien, de 36 a 42 sorties, porte un PREFIXE de cet ordre. `HydroModel.load` s'en sert pour relire, par leur nom, les lignes d'un point de reprise qui ne porte pas la liste de ses sorties.
LEGACY_FIELD_ORDER = (
    "K_sat_1", "K_sat_2", "K_sat_3", "porosity_1", "porosity_2", "porosity_3",
    "theta_fc_1", "theta_fc_2", "theta_fc_3", "theta_wp_1", "theta_wp_2", "theta_wp_3",
    "f_root_1", "f_root_2", "f_root_3", "C_f", "T_melt", "T_snow", "interception_capacity",
    "manning_n", "frost_alpha", "f_wetland", "f_vert_1", "f_vert_3", "k_gw", "T_gw", "K_atm",
    "alpha_T", "vg_n", "f_vert_2", "K_musk_hours", "x_musk", "K_c", "rain_hours", "Z2", "Z3",
    "vsa_b", "krec", "diff_gel", "fs_neige", "dT_canopee_feu", "dT_canopee_conif", "k_sub",
)

# Centre (valeur pour une sortie brute nulle) et pente au centre des sorties log-normales,
# repris des anciennes lois exp(0,3 x + log centre) pour que les points de reprise existants
# rendent la meme valeur au voisinage du centre. Valeurs declarees dans [field_constraints].
_LOG_CENTER_FIELDS = ("K_sat_1", "K_sat_2", "K_sat_3", "k_gw", "krec", "k_sub", "k_vert_3", "k_lat_3", "c_conn_3", "hillslope_factor", "K_aquifer", "vsa_exponent", "bedrock_depth_factor", "conductivity_decay_length", "rock_layer_thickness") + VG_DIRECT_FIELDS + ("river_bed_factor",)


def _log_center(field_name: str) -> float:
    if field_name not in _LOG_CENTER_FIELDS:
        raise KeyError(field_name)
    return float(settings.get(f"field_constraints.log_center_{field_name}"))


def _log_slope() -> float:
    return float(settings.get("field_constraints.log_slope"))


def field_bounds_from_toml(cfg):
    """Bornes declarees dans un TOML : `[field.bounds]`, plus les cles historiques de `[soil]`.

    Les cles `z2_min`, `z2_max`, `z3_min`, `z3_max` de `[soil]` n'etaient pas transmises par le
    pilote ; elles passent par la meme table. Une sortie inconnue est refusee bruyamment.
    """
    out = {}
    if not cfg:
        return out
    soil = cfg.get("soil") or {}
    for field_name, a, b in (("Z2", "z2_min", "z2_max"), ("Z3", "z3_min", "z3_max")):
        if a in soil or b in soil:
            lo0, hi0 = FIELD_BOUNDS[field_name][:2]
            out[field_name] = (float(soil.get(a, lo0)), float(soil.get(b, hi0)))
    for field_name, v in ((cfg.get("field") or {}).get("bounds") or {}).items():
        if field_name not in FIELD_BOUNDS:
            raise KeyError(f"[field.bounds] : sortie inconnue {field_name}, attendu {sorted(FIELD_BOUNDS)}")
        out[field_name] = (float(v[0]), float(v[1]))
    return out


@dataclass
class SpatialParams:
    """Per-node hydrological parameters output by the spatial field network.

    All tensors have shape (n_nodes,).

    Soil
    ----
    K_sat_{1,2,3}   Saturated hydraulic conductivity per layer (m/day).
    porosity_{1,2,3} Total porosity (m3/m3).
    theta_fc_{1,2,3} Field capacity (m3/m3).
    theta_wp_{1,2,3} Wilting point (m3/m3).

    Snow
    ----
    C_f             Degree-day melt factor (mm/C/day).
    T_melt          Melting temperature threshold (C), near 0.

    Routing
    -------
    manning_n       Manning roughness coefficient (profondeur d'eau diagnostique seulement).
    K_musk_hours    Muskingum travel time (hours) [4, 48].
    x_musk          Muskingum weighting factor [0, 0.5].

    Soil physics
    ------------
    vg_n            van Genuchten n shape parameter [1.3, 2.7].

    SORTIES RETIREES LE 2026-11-07 : f_root_{1,2,3}, T_snow, interception_capacity, frost_alpha, f_wetland, f_vert_{1,2,3}, alpha_T, rain_hours et vsa_b. Rien dans la simulation ne les lisait ; elles coutaient de la capacite au champ, et le prior physique tirait sur deux d'entre elles a travers le tronc partage. L'ordre des sorties d'avant cette date est `LEGACY_FIELD_ORDER`, qui sert a relire les anciens points de reprise.
    """

    # Soil per layer (4 params x 3 layers)
    K_sat_1: Tensor; K_sat_2: Tensor; K_sat_3: Tensor
    porosity_1: Tensor; porosity_2: Tensor; porosity_3: Tensor
    theta_fc_1: Tensor; theta_fc_2: Tensor; theta_fc_3: Tensor
    theta_wp_1: Tensor; theta_wp_2: Tensor; theta_wp_3: Tensor
    # Snow
    C_f: Tensor
    T_melt: Tensor
    # Routing : Manning ne sert qu'a la profondeur d'eau diagnostique (HydroModel._water_depth)
    manning_n: Tensor
    # Groundwater : lu par le reservoir restituant seulement, pas par la nappe libre
    k_gw: Tensor            # aquifer recession coefficient (1/day) [0.001, 0.14]
    # Stream temperature : lus seulement quand use_temperature est vrai
    T_gw: Tensor            # groundwater temperature (C) [3, 13]
    K_atm: Tensor           # atmospheric heat exchange coefficient (1/day) [0.05, 0.55]
    vg_n: Tensor            # van Genuchten n shape parameter [1.3, 2.7]
    K_musk_hours: Tensor    # Muskingum travel time (hours) [4, 48]
    x_musk: Tensor          # Muskingum weighting factor [0.01, 0.49]
    # ETP scaling — équivalent au "coefficient multiplicatif" d'Hydrotel
    # (cf .par files SLSO MG24HS_2020 = 0.85 sur McGuinness, autres 0.5-1.0).
    K_c: Tensor             # ETP crop/calibration coefficient [0.3, 1.5]
    # Soil layer thicknesses (m). Z1 fixe (root zone), Z2 et Z3 learnables.
    # Permet adaptation au bouclier (sol mince) vs alluvions (sol profond).
    Z2: Tensor              # default range [0.30, 1.50] m
    Z3: Tensor              # default range [0.50, 4.00] m

    # RECHARGE PROFONDE, par noeud (2026-08-20). Elle etait un SCALAIRE GLOBAL de la
    # colonne : une seule valeur pour toute une region. C'est bloquant pour ce que le
    # projet doit livrer -- une recharge qui ne varie pas dans l'espace ne peut ni
    # suivre la geologie, ni repondre a l'urbanisation d'un territoire agricole, ni
    # etre confrontee a une carte regionale qui va de 0 a 400 mm/an sur quelques
    # dizaines de kilometres. Sortie du champ spatial, elle recoit les descripteurs
    # territoriaux, dont l'occupation du sol.
    krec: Tensor            # drainage profond L3 -> aquifere (m/h) [1e-7, 1e-4]
    # ── PROPRIETES THERMIQUES DU SOL (gel de Rankinen) ───────────────────────
    # Remarque d'Essi (2026-08-27) : « le gel doit etre physique, en fonction de la
    # temperature et de la diffusion de la chaleur dans le sol ». Ces trois grandeurs
    # etaient des SCALAIRES GLOBAUX identiques sur les 25 656 troncons de la province,
    # et la docstring du clone le disait elle-meme (« KT/CS/CIce uniformes donc le type
    # n'entre pas »). Une argile saturee et un sable sec gelaient donc identiquement,
    # alors que leurs proprietes thermiques different d'un facteur trois a quatre.
    # Elles sont IDENTIFIABLES separement parce qu'elles agissent sur des choses
    # differentes : la conductivite sur la vitesse de descente du front, la capacite
    # sur son inertie, l'amortissement nival sur le couplage a l'air.
    # UNE SEULE sortie, pas deux (correction du 2026-08-27). Rankinen ne depend du sol
    # que par le RAPPORT conductivite / capacite, c'est-a-dire la diffusivite : sa
    # relaxation vaut dt * kt / (ca * (2z)^2) = dt * alpha / (2z)^2. Exposer les deux
    # grandeurs creait donc une REDONDANCE, et le champ l'a exploitee -- apres deux
    # epochs, conductivite et capacite apprises etaient anti-correlees a -0.920 d'un
    # troncon a l'autre, ce qui est thermodynamiquement impossible (les deux croissent
    # avec la teneur en eau). Le modele ne trichait pas : il tirait sur une
    # parametrisation mal posee. Un parametre qui dit ce qu'il fait vaut mieux que deux
    # qui se compensent.
    diff_gel: Tensor        # diffusivite thermique APPARENTE (m2/s) [4e-8, 2.2e-7]
    fs_neige: Tensor        # amortissement par le couvert nival (1/m) [0.5, 6.0]
    # ── Retard de fonte par la canopee (2026-08-28, R56) ──────────────────────
    # Hydrotel coordonne son freshet avec un SEUIL DE FONTE PAR CLASSE d'occupation,
    # cale contre le debit : +3.35 degres sous conifere sur sagu/outv/abit, ce qui
    # n'autorise la fonte que 0.7 % des jours de decembre a mars contre 4.1 % au seuil
    # physique. C'est un verrou, pas une loi de fonte. Il encode un processus REEL
    # (contenu de froid + ombrage de canopee : un manteau sous resineux a +2 degres
    # d'air n'a pas l'energie de fondre, cf. Cryosphere 15:5371 au BEREV), mais comme
    # une constante calibree contre l'hydrogramme, donc sans garantie hors calage.
    # On le remplace ici par un champ APPRIS, rendu identifiable par sa structure
    # plutot que par un ancrage : le seuil de reference est celui du terrain DECOUVERT
    # (T_melt), et chaque strate de couvert ne peut que le RETARDER. D'ou deux offsets
    # strictement non negatifs, empiles :
    #     seuil_decouvert = T_melt
    #     seuil_feuillu   = T_melt + dT_canopee_feu
    #     seuil_conifere  = T_melt + dT_canopee_feu + dT_canopee_conif
    # L'ordre conifere >= feuillu >= decouvert est donc vrai PAR CONSTRUCTION, et c'est
    # ce qui empeche les trois seuils de se compenser librement. Les deux calages
    # d'Hydrotel respectent cet ordre, mais s'accordent mal sur l'amplitude (offsets de
    # 2.95 degres sur la famille sagu contre 0.35 sur la famille gasp) : c'est
    # precisement pourquoi ils entrent comme PRIOR FAIBLE et non comme ancrage.
    dT_canopee_feu: Tensor    # retard de fonte sous feuillu, vs decouvert (C) [0, 3]
    dT_canopee_conif: Tensor  # retard SUPPLEMENTAIRE sous conifere (C) [0, 3]
    # ── PLAFOND DE PERCOLATION DU SUBSTRATUM ────────────────────────────────
    # Derniere sortie, et c'est voulu : la construction rend exactement KSUB_REF quand la
    # sortie brute vaut zero, si bien qu'un ancien point de reprise, dont fc_out est complete
    # par des zeros en poids ET en biais, se charge sans rien changer.
    k_sub: Tensor           # plafond de percolation du substratum (m/h) [2e-6, 2e-3]
    # ── SORTIES DE LA COUCHE 3 PAR DARCY (2026-11-16) ────────────────────────
    # Percolation K_v · Se^c et lateral K_h · Se^c · sin(pente) · z3, Se = theta / theta_s.
    # La conductivite ne se predit ni par la granulometrie ni par une carte (compaction,
    # structure, macropores) : les trois grandeurs sont apprises par troncon sur des plages tres
    # larges, en log10. Ajoutees en fin de liste : un ancien point de reprise les recoit a leur centre.
    k_vert_3: Tensor        # conductivite verticale a saturation sous la couche 3 (m/h)
    k_lat_3: Tensor         # conductivite laterale a saturation de la couche 3 (m/h)
    c_conn_3: Tensor        # exposant de connectivite des pores de la couche 3 (-)
    hillslope_factor: Tensor  # facteur de conductivite effective de versant (-) [1, 1000]
    # Conductivite effective de l'aquifere de versant (m/j), loi de Dupuit-Boussinesq de la nappe (2026-11-19).
    K_aquifer: Tensor       # [0,01, 1000] m/j, en log10
    # Exposant b de la part ruisselee sur aire saturee, (theta1/thetas1)^b, par troncon (2026-11-25) ; lu si column.saturated_area_exponent_from_field.
    vsa_exponent: Tensor    # [2, 32] sans dimension, en log10
    # Facteur sur la profondeur du roc de la carte, par troncon (2026-11-27) ; lu si column.bedrock_depth_table est pose.
    bedrock_depth_factor: Tensor  # [0.25, 4] sans dimension, en log10
    # Longueur de decroissance de la conductivite de la couche 3 avec la profondeur (2026-11-28) ; lue si column.conductivity_decay est pose.
    conductivity_decay_length: Tensor  # [0.1, 100] m, en log10
    # Epaisseur du roc fracture sous le profil (2026-11-28) ; lue si groundwater.fractured_rock est pose.
    rock_layer_thickness: Tensor  # [5, 100] m, en log10
    # Courbe de Mualem-van Genuchten parametree directement (2026-11-30) ; lues si column.vg_direct est pose, theta_s etant la porosite
    # de la couche et theta_r celui de la classe de texture du troncon. Couche 1, puis sol profond (couches 2 et 3, tranches).
    vg_alpha_1: Tensor      # [0,5, 15] 1/m, en log10
    vg_n_1: Tensor          # [1,1, 3,0] sans dimension, en log10
    vg_alpha_deep: Tensor   # [0,5, 15] 1/m, en log10
    vg_n_deep: Tensor       # [1,1, 3,0] sans dimension, en log10
    # Facteur sur la profondeur du lit de la riviere (2026-12-03) ; lu si column.river_bed_learned est pose.
    river_bed_factor: Tensor  # [0.01, 1] sans dimension, en log10

    N_PARAMS: ClassVar[int] = 44

    @classmethod
    def from_tensor(cls, x: Tensor) -> "SpatialParams":
        """Reconstruct from (n_nodes, N_PARAMS) tensor."""
        fields = [x[:, i] for i in range(cls.N_PARAMS)]
        return cls(*fields)

    def to_tensor(self) -> Tensor:
        """Stack all parameter fields into (n_nodes, N_PARAMS) tensor.

        Inverse of ``from_tensor``: column i corresponds to field i.
        """
        import dataclasses
        return torch.stack(
            [getattr(self, f.name) for f in dataclasses.fields(self)],
            dim=-1,
        )


class SpatialFieldNetwork(nn.Module):
    """NeRF-style MLP: (coords + territorial features) -> hydrological params.

    Parameters
    ----------
    n_territorial : int
        Number of territorial indicator features (default 17).
    n_coord_freqs : int
        Number of Fourier frequency bands for (lon, lat) encoding.
    hidden : int
        Width of hidden layers.
    dropout : float
        MC Dropout rate (set > 0 to enable standard nn.Dropout).
    param_mode : str
        "nerf" for spatially-varying parameters (~13k params)
        "static" for global parameters like Hydrotel (32 params)
    """

    def __init__(
        self,
        n_territorial: int = 17,
        n_coord_freqs: int = 6,
        hidden: int = 256,
        dropout: float = 0.0,
        param_mode: str = "nerf",
        soil_bounds: dict | None = None,
        field_bounds: dict | None = None,
        predict_lake_params: bool = False,
        n_nodes: int | None = None,
        use_latent_codes: bool = False,
        latent_dim: int = 8,
        latent_mode: str = "additive",
    ) -> None:
        super().__init__()
        self.n_territorial = n_territorial
        self.param_mode = param_mode
        # Codes latents par nœud (effet aléatoire spatial, type auto-décodeur).
        # Le NeRF lie les paramètres aux features ; deux bassins aux features
        # semblables reçoivent des params semblables → pics moyennés (déficit vs
        # Hydrotel calibré par bassin). Un code latent z_n par nœud, concaténé
        # aux features, laisse chaque bassin DÉVIER pour caler ses propres pics ;
        # le shrinkage L2 (vers 0) = partial pooling : adapte aux jauges, retombe
        # au feature-mean ailleurs. Init 0 → départ identique au NeRF sans codes.
        # latent_mode :
        #   "additive" (défaut) — effet aléatoire MIXTE : raw = NeRF(features) +
        #     z_n, où z_n est un offset par nœud PAR PARAMÈTRE ajouté aux params
        #     bruts avant contraintes. C'est la vraie structure d'effet mixte
        #     (effet fixe = NeRF, effet aléatoire = z_n), chaque bassin dévie
        #     DIRECTEMENT ses params sans passer par le goulot du tronc.
        #   "input" — z_n (dim latent_dim) concaténé aux features en entrée du
        #     tronc (auto-décodeur). Indirect : le nudge est filtré par le tronc.
        # Shrinkage L2 (w_latent_reg) dans les deux cas = partial pooling.
        self.use_latent_codes = bool(use_latent_codes) and param_mode != "static"
        self.latent_mode = latent_mode
        self.latent_dim = int(latent_dim) if self.use_latent_codes else 0
        if self.use_latent_codes:
            if n_nodes is None:
                raise ValueError("use_latent_codes=True requiert n_nodes")
            n_z = SpatialParams.N_PARAMS if latent_mode == "additive" else self.latent_dim
            self.latent_codes = nn.Parameter(torch.zeros(n_nodes, n_z))
        # Tête de lac optionnelle : k_lake et beta par nœud (sortie séparée de
        # fc_out pour ne pas changer N_PARAMS ni casser les checkpoints
        # existants). Câblée au LakeModule par HydroModel quand activée.
        self.predict_lake_params = predict_lake_params
        # Soil bounds (configurable via toml [soil] section).
        # Z1 is fixed (passed to SoilModule directly), Z2/Z3 are learnable
        # within these bounds.
        defaults = dict(
            z2_min=0.30, z2_max=1.50,
            z3_min=0.50, z3_max=4.00,
        )
        if soil_bounds:
            defaults.update(soil_bounds)
        self.soil_bounds = defaults
        # Table des bornes en vigueur : defauts, puis soil_bounds historiques, puis field_bounds.
        self.bounds = {k: tuple(v) for k, v in FIELD_BOUNDS.items()}
        for field_name, a, b in (("Z2", "z2_min", "z2_max"), ("Z3", "z3_min", "z3_max")):
            self.bounds[field_name] = (float(defaults[a]), float(defaults[b])) + tuple(FIELD_BOUNDS[field_name][2:])
        for field_name, v in (field_bounds or {}).items():
            if field_name not in FIELD_BOUNDS:
                raise KeyError(f"borne pour une sortie inconnue : {field_name}")
            self.bounds[field_name] = (float(v[0]), float(v[1])) + tuple(FIELD_BOUNDS[field_name][2:])

        if param_mode == "static":
            self.static_params = nn.Parameter(torch.randn(SpatialParams.N_PARAMS) * 0.1)
            if predict_lake_params:
                self.fc_lake_static = nn.Parameter(torch.zeros(2))
        else:
            # NeRF mode: MLP mapping coordinates to parameters
            # n_coord_freqs < 0 : AUCUNE position, ni brute ni encodee. Le champ devient un
            # perceptron sur les seuls attributs, comme chez Song et coauteurs (2024) ; sert
            # a mesurer ce que la position apporte et ce qu'elle coute en reproductibilite.
            self.use_position = n_coord_freqs >= 0
            self.coord_enc = FourierPositionalEncoding(n_freqs=max(n_coord_freqs, 0), include_input=True)
            coord_dim = self.coord_enc.out_dim(2) if self.use_position else 0
            # Les codes ne grossissent l'entrée du tronc qu'en mode "input".
            _latent_in = self.latent_dim if (self.use_latent_codes and self.latent_mode == "input") else 0
            in_dim = coord_dim + n_territorial + _latent_in

            self.fc1 = nn.Linear(in_dim, hidden)
            self.fc2 = nn.Linear(hidden + in_dim, hidden)  # skip connection
            self.fc_out = nn.Linear(hidden, SpatialParams.N_PARAMS)
            self.act = nn.SiLU()
            self.drop1 = nn.Dropout(p=dropout)
            self.drop2 = nn.Dropout(p=dropout)
            # EPAISSEUR DE LA COUCHE 1 PAR TRONCON (2026-10-29, R439) : tete separee de fc_out pour
            # que les points de reprise existants se relisent ; poids nuls et biais rendant
            # column.z1, donc un depart identique a la couche uniforme.
            if settings.get("spatial.z1_head"):
                lo, hi = self.bounds["Z1"][:2]
                u = (float(settings.get("column.z1")) - lo) / (hi - lo)
                self.fc_z1 = nn.Linear(hidden, 1)
                nn.init.zeros_(self.fc_z1.weight)
                with torch.no_grad():
                    self.fc_z1.bias.fill_(math.log(u / (1.0 - u)))
            if predict_lake_params:
                # 2 sorties : k_lake (log) et beta. Biais initialisé pour
                # reproduire les défauts globaux (k=1e-4, beta=1.5) au départ.
                self.fc_lake = nn.Linear(hidden, 2)
                nn.init.zeros_(self.fc_lake.weight)
                with torch.no_grad():
                    # inverse des bornes appliquées dans lake_params()
                    self.fc_lake.bias[0] = 0.0  # k_lake → centre log = 1e-4
                    self.fc_lake.bias[1] = 0.0  # beta  → centre = 1.5

    def init_from_literature(
        self,
        targets: dict[str, float] | None = None,
        weight_shrink: float | None = None,
    ) -> None:
        """Initialise fc_out bias so _apply_constraints produces literature defaults.

        Shrinks fc_out.weight so all nodes start near identical parameters,
        then the MLP learns spatial variation from there.  This avoids the
        cold-start problem where random init puts K_sat 50x too high.

        Parameters
        ----------
        weight_shrink :
            Factor applied to ``fc_out.weight`` after Xavier init. Smaller =
            more uniform start (closer to literature targets on every node);
            larger = more spatial signal but more dispersion around the
            literature targets. Default ``0.1`` (was ``0.01`` historically —
            that legacy value made the NeRF effectively spatially constant
            and required impractically long training to break uniformity).
            At ``0.1`` the per-node deviation from literature is roughly ±5%
            of the bias scale at init.

        References for default values
        -----------------------------
        - Soil hydraulics (K_sat, porosity, theta_fc, theta_wp):
            Rawls et al. (1982). Estimation of soil water properties.
            Trans. ASAE 25(5):1316-1320.  Beven (2001) scale factor for
            sub-daily intensity → daily timestep.
        - Snow degree-day (C_f, T_melt):
            Hock (2003). Temperature index melt modelling. J. Hydrol. 282.
        - Manning's n: Chow (1959) Open-Channel Hydraulics, table 5-6.
        - Reference ET (Penman-Monteith): Allen et al. (1998) FAO-56.
        - Muskingum (K, x): Chow et al. (1988) Applied Hydrology, ch. 9.

        Parameters
        ----------
        targets : dict, optional
            Mapping of parameter names to target physical values.
            Missing keys fall back to literature averages for temperate
            forested loam/silt_loam catchments.
        """
        import math

        if self.param_mode == "static":
            # For static mode, set raw params directly
            bias = self._literature_raw_vector(targets)
            self.static_params.data.copy_(bias)
            return

        # Shrink output weights so initial output ≈ bias + small per-node deviation
        if weight_shrink is None:
            weight_shrink = float(settings.get("field_constraints.literature_weight_shrink"))
        with torch.no_grad():
            self.fc_out.weight.mul_(weight_shrink)
            bias = self._literature_raw_vector(targets)
            self.fc_out.bias.data.copy_(bias)

    # Backward compatibility alias (deprecated — use init_from_literature)
    init_from_hydrotel = init_from_literature

    def _literature_raw_vector(self, targets: dict[str, float] | None = None) -> Tensor:
        """Compute raw (pre-constraint) values that produce literature targets."""
        import math

        # Defaults: literature averages for temperate forested loam/silt_loam
        # K_sat: Rawls 1982 (cm/h × 24 = m/day), Beven 2001 sub-daily scale ×0.3
        #   loam:      0.0132 m/h × 24 = 0.317 m/day
        #   silt_loam: 0.0068 m/h × 24 = 0.163 m/day → moyenne ~0.24 m/day
        #   ×0.3 (Beven) → 0.080 m/day couche 1, décroissant avec profondeur
        d = {
            # K_sat effectif (m/day) — Rawls 1982 × Beven 2001 sub-daily factor
            "K_sat_1": 0.080, "K_sat_2": 0.040, "K_sat_3": 0.015,
            # Porosity — Rawls 1982: loam=0.434, silt_loam=0.486
            "porosity_1": 0.46, "porosity_2": 0.44, "porosity_3": 0.42,
            # theta_fc — Rawls 1982: loam=0.270, silt_loam=0.330
            "theta_fc_1": 0.30, "theta_fc_2": 0.30, "theta_fc_3": 0.28,
            # theta_wp — Rawls 1982: loam=0.117, silt_loam=0.133
            "theta_wp_1": 0.125, "theta_wp_2": 0.125, "theta_wp_3": 0.12,
            # Snow degree-day — Hock 2003, typical 4-5 mm/°C/day boreal
            "C_f": 4.5, "T_melt": -0.5,
            # Manning's n — Chow 1959, table 5-6, mixed natural channel
            "manning_n": 0.10,
            # Groundwater — recession ~50 jours (k_gw=0.02), réaliste pour
            # aquifères peu profonds tempérés. Auparavant 0.005 (140 jours).
            "k_gw": 0.02,
            # Stream temperature
            "T_gw": 6.0, "K_atm": 0.20,
            # van Genuchten n — loam ~1.5
            "vg_n": 1.5,
            # Muskingum
            "K_musk_hours": _kmusk()[2], "x_musk": 0.20,
            # ETP scaling — défaut 1.0 (FAO-56 reference comme Hydrotel PM).
            "K_c": 1.0,
            # Soil layer thicknesses — Hydrotel BV3C standard
            "Z2": 0.70,
            "Z3": 1.00,
            "krec": KREC_REF,
            # PROPRIETES THERMIQUES : valeurs du C++ (rankinen.cpp), pour que le champ
            # DEMARRE sur le clone fidele. Sans cela il partirait au MILIEU des bornes
            # (1.35, 1.75e6, 3.25), donc sur une autre physique de gel, et l'ecart
            # mesure ne serait plus attribuable au degre de liberte ajoute. Erreur
            # commise puis corrigee le 2026-08-27.
            "diff_gel": 1.6e-7,     # = 0.8 / (1e6 + 4e6), la valeur du C++
            "fs_neige": 2.35,
            # Retards de canopee (R56). Prior FAIBLE et volontairement median : les
            # deux familles de calage d'Hydrotel donnent 2.95/2.95 (sagu, outv, abit)
            # et 0.35/0.34 (gasp, mont, slso) pour le meme processus physique. Un
            # ecart d'un facteur huit sur une constante calee contre le debit dit que
            # ce n'est pas une mesure ; on part au milieu et on laisse la contrainte
            # d'ordre plus les observables faire le travail.
            "dT_canopee_feu": 1.0,
            "dT_canopee_conif": 1.0,
            "k_sub": KSUB_REF,
        }
        if targets:
            d.update(targets)
        # Source unique de vérité : physical_prior_loss tire vers CES cibles
        # (résolues, overrides config inclus). Avant, le prior avait ses propres
        # constantes contradictoires avec l'init (K_c 0.85 vs init 1.0/0.6,
        # C_f 3.0 vs 4.5, porosity 0.40 uniforme vs 0.46/0.44/0.42), ce qui
        # créait un gradient uniforme synchronisant dès le premier pas (revue
        # 2026-07-01).
        self._prior_targets = dict(d)

        def inv_bounded(val, lo, hi):
            """Inverse of lo + (hi-lo)*sigmoid(x) → logit."""
            frac = (val - lo) / (hi - lo)
            frac = max(1e-4, min(1.0 - 1e-4, frac))
            return math.log(frac / (1.0 - frac))

        B = self.bounds

        def inv_bound(field_name, val):
            """Inverse de `borne` dans _apply_constraints : sortie brute qui rend `val`."""
            if field_name in (getattr(self, "node_bounds", None) or set()):
                return 0.0   # bornes par troncon : le brut nul rend la valeur de texture
            if any(k == field_name or k.startswith(field_name + "_") for k in getattr(self, "priors", {})):
                return 0.0   # prior par troncon : le brut nul rend le centre
            lo, hi = B[field_name][0], B[field_name][1]
            if len(B[field_name]) > 2 and B[field_name][2] == "log":
                llo, lhi = math.log(lo), math.log(hi)
                c = min(max(math.log(_log_center(field_name)), llo + 1e-6 * (lhi - llo)), lhi - 1e-6 * (lhi - llo))
                u = (c - llo) / (lhi - llo)
                b0 = math.log(u / (1.0 - u))
                a = _log_slope() / ((lhi - llo) * u * (1.0 - u))
                f = (math.log(val) - llo) / (lhi - llo)
                f = max(1e-4, min(1.0 - 1e-4, f))
                return (math.log(f / (1.0 - f)) - b0) / a
            return inv_bounded(val, lo, hi)

        raw = torch.zeros(SpatialParams.N_PARAMS)
        i = 0
        for layer in range(3):
            raw[i] = inv_bound(f"K_sat_{layer + 1}", d[f"K_sat_{layer + 1}"]); i += 1
        for layer in range(3):
            raw[i] = inv_bound("porosity", d[f"porosity_{layer + 1}"]); i += 1
        for layer in range(3):
            raw[i] = inv_bound("theta_fc_frac", d[f"theta_fc_{layer + 1}"] / d[f"porosity_{layer + 1}"]); i += 1
        for layer in range(3):
            raw[i] = inv_bound("theta_wp_frac", d[f"theta_wp_{layer + 1}"] / d[f"theta_fc_{layer + 1}"]); i += 1
        for field_name in ("C_f", "T_melt", "manning_n", "k_gw", "T_gw", "K_atm", "vg_n"):
            raw[i] = inv_bound(field_name, d[field_name]); i += 1
        # Schema travel_time : la sortie module le temps de parcours longueur / celerite ; zero = celerite declaree.
        raw[i] = 0.0 if settings.get("routing.scheme") == "travel_time" else inv_bounded(d["K_musk_hours"], _kmusk()[0], _kmusk()[1]); i += 1
        for field_name in ("x_musk", "K_c", "Z2", "Z3", "krec", "diff_gel", "fs_neige", "dT_canopee_feu", "dT_canopee_conif", "k_sub"):
            raw[i] = inv_bound(field_name, d[field_name]); i += 1

        return raw

    # Backward compatibility alias (deprecated — use _literature_raw_vector)
    _hydrotel_raw_vector = _literature_raw_vector

    def forward(
        self,
        coords: Tensor,
        territorial: Tensor,
    ) -> SpatialParams:
        """
        Args:
            coords: (n_nodes, 2)  [lon, lat] in degrees, normalised.
            territorial: (n_nodes, n_territorial)
        Returns:
            SpatialParams with one value per node per parameter.
        """
        if self.param_mode == "static":
            # Static mode: same parameters for all nodes
            n_nodes = coords.shape[0]
            raw = self.static_params.unsqueeze(0).expand(n_nodes, -1)
        else:
            h = self._trunk(coords, territorial)
            raw = self.fc_out(h)
            if self.use_latent_codes and self.latent_mode == "additive":
                # Effet aléatoire : offset par nœud sur les params BRUTS (avant
                # contraintes). raw = effet_fixe(features) + effet_aléatoire(z_n).
                # CONJOINT multi-régions : latent_codes est dimensionné sur le
                # TOTAL des nœuds ; latent_offset (défaut 0) sélectionne la
                # tranche de la région courante.
                off = int(getattr(self, "latent_offset", 0))
                raw = raw + self.latent_codes[off:off + raw.shape[0]]

        _sp = getattr(self, "sans_position_pour", None)
        if _sp and self.param_mode != "static":
            # DIAGNOSTIC (2026-10-05) : les sorties nommees sont recalculees avec la position
            # fixee au centre du domaine, si bien qu'elles ne varient plus qu'avec les attributs
            # du troncon. Mesure ce que la geographie apporte a un parametre (R303).
            from dataclasses import fields as _fds
            _field_names = [f.name for f in _fds(SpatialParams)]
            _c0 = coords.mean(dim=0, keepdim=True).expand_as(coords)
            _raw0 = self.fc_out(self._trunk(_c0, territorial))
            _col = torch.zeros(raw.shape[1], dtype=torch.bool, device=raw.device)
            for _n in _sp:
                _col[_field_names.index(_n)] = True
            raw = torch.where(_col.unsqueeze(0), _raw0, raw)

        _rh = getattr(self, "routing_head", None)
        if _rh is not None:
            # TETE DU TEMPS DE TRANSFERT (2026-10-04, opt-in) : une combinaison lineaire des
            # attributs du troncon, nulle au depart, ajoutee a la sortie brute de K_musk. Le
            # temps juste depend du terrain (R291 : court en Montérégie, long en Outaouais),
            # et la derniere couche du champ ne le deplace guere en huit epoques (R242) ;
            # cette tete a son propre taux d'apprentissage.
            _col = torch.zeros_like(raw)
            _col[:, self._k_musk_row] = _rh(territorial.to(raw.dtype)).squeeze(-1)
            raw = raw + _col

        # DIAGNOSTIC (2026-10-14) : `raw_imposed` remplace la sortie brute par un champ fourni,
        # par exemple celui de modeles territoriaux, pour juger un champ sans son reseau ;
        # `dernier_brut` garde la derniere sortie brute pour l'exporter.
        _bi = getattr(self, "raw_imposed", None)
        if _bi is not None:
            raw = _bi.to(device=raw.device, dtype=raw.dtype)
        self.last_raw = raw.detach()
        if getattr(self, "capture_raw", False) and raw.requires_grad:
            # Sonde des conflits (2026-10-14) : garde la sortie brute et son gradient.
            # Toutes les sorties du bloc sont gardees : le champ est appele par la simulation
            # puis par l'ancrage sur la litterature, et seule la somme fait le gradient du bloc.
            raw.retain_grad()
            self.raw_capture = getattr(self, "raw_capture", []) + [raw]
        sp = self._apply_constraints(raw)
        if getattr(self, "fc_z1", None) is not None:
            lo, hi = self.bounds["Z1"][:2]
            sp.Z1 = lo + (hi - lo) * torch.sigmoid(self.fc_z1(h).squeeze(-1))
        return sp

    def rescale_raw_output(self, field_name: str, factor: float) -> None:
        """Multiplie la sortie brute d'un champ par `factor` (ligne de fc_out, biais et codes latents additifs), sans toucher aux autres sorties."""
        from dataclasses import fields as _f
        i = [f.name for f in _f(SpatialParams)].index(field_name)
        with torch.no_grad():
            self.fc_out.weight[i].mul_(factor)
            self.fc_out.bias[i].mul_(factor)
            if self.use_latent_codes and self.latent_mode == "additive":
                self.latent_codes[:, i].mul_(factor)

    def enable_routing_head(self, n_territorial: int) -> None:
        """Ajoute la tete lineaire du temps de transfert (parametres routing_head.*), nulle au depart."""
        from dataclasses import fields as _f
        self._k_musk_row = [f.name for f in _f(SpatialParams)].index("K_musk_hours")
        self.routing_head = nn.Linear(n_territorial, 1)
        nn.init.zeros_(self.routing_head.weight)
        nn.init.zeros_(self.routing_head.bias)

    def latent_reg(self) -> Tensor:
        """Pénalité de shrinkage L2 des codes latents (partial pooling).

        Tire les z_n vers 0 : chaque bassin ne dévie du feature-mean que si ses
        données le justifient. Zéro si les codes sont désactivés.
        """
        if self.use_latent_codes:
            return self.latent_codes.pow(2).mean()
        return torch.zeros((), device=self.fc_out.weight.device)

    # REPERE FIXE, ET C'EST UN CORRECTIF MAJEUR (2026-08-30).
    # La version precedente calculait le centre ET l'echelle SUR LE LOT PASSE :
    #     lat0 = lat.mean() ; scale = max(|x|.max(), |y|.max())
    # Le champ n'etait donc pas une fonction de la POSITION mais de la position
    # RELATIVE A LA BOITE ENGLOBANTE DU DOMAINE CHARGE. Mesure sur les 17 708 noeuds
    # communs entre un domaine de 6 plateformes et un de 14 : l'echelle passe de 572 a
    # 1111 km et les coordonnees projetees d'un MEME troncon se deplacent de 0.195 en
    # mediane, 0.62 au maximum, sur une plage totale de -1 a 1. Le meme fichier de poids
    # rendait donc 0.4513 de KGE median sur 14 plateformes et 0.7059 sur 6, aux MEMES
    # stations : ce n'etait pas une regression, c'etaient d'autres entrees.
    #
    # Trois consequences, toutes levees par le repere fixe. Une comparaison entre deux
    # ensembles de plateformes redevient valide. Un modele entraine peut etre applique a
    # un nouveau territoire sans que ses parametres se deplacent, ce que le claim de
    # regionalisation exige. Et la carte du champ cesse de dependre de ce qu'on charge.
    #
    # Constantes : centre (-72, 52) et rayon 1200 km, mesures sur l'emprise reelle des
    # quatorze plateformes (lon -80.4 a -55.8, lat 43.3 a 53.1 ; rayon max 1109 km).
    # Elles sont FIXES a dessein -- les recalculer sur les donnees reintroduirait la
    # dependance qu'on vient de retirer.
    _LON0 = -72.0
    _LAT0 = 52.0
    _RADIUS_KM = 1200.0

    def _project_coords(self, coords: Tensor) -> Tensor:
        """Projette (lon, lat) en degres vers des coordonnees ISOTROPES, repere FIXE.

        Les degres lon/lat ne sont pas isotropes : a la latitude phi, 1 degre de
        longitude vaut cos(phi)*111 km contre 111 km pour 1 degre de latitude. Traiter
        (lon, lat) comme cartesien distord l'encodage de Fourier. On applique donc une
        projection equirectangulaire vers des kilometres, puis on divise par un rayon
        CONSTANT. Le resultat ne depend que du point, jamais du lot.
        """
        import math
        lon, lat = coords[:, 0], coords[:, 1]
        x = (lon - self._LON0) * math.cos(math.radians(self._LAT0)) * 111.32
        y = (lat - self._LAT0) * 110.574
        return torch.stack([x / self._RADIUS_KM, y / self._RADIUS_KM], dim=-1)

    def _trunk(self, coords: Tensor, territorial: Tensor) -> Tensor:
        """Tronc NeRF partagé (fc1 → skip → fc2) → features cachées h."""
        feats = [territorial]
        if getattr(self, "use_position", True):
            feats.insert(0, self.coord_enc(self._project_coords(coords)))  # (n_nodes, coord_dim)
        if self.use_latent_codes and self.latent_mode == "input":
            # z_n aligné sur l'ordre des nœuds (coords couvre tous les nœuds).
            feats.append(self.latent_codes)
        x0 = torch.cat(feats, dim=-1)  # (n_nodes, in_dim)
        h = self.drop1(self.act(self.fc1(x0)))
        h = torch.cat([h, x0], dim=-1)              # skip connection
        return self.drop2(self.act(self.fc2(h)))

    def set_lake_anchor(self, area_lac_km2, a_ref_km2: float = 20.0, k0: float = 1e-4,
                        alpha: float = 1.0):
        """Ancre k_lake sur la loi d'exutoire : k0 * (a_ref / A)^alpha, jamais au-dessus
        de k0 (la reponse SATURE vers le haut : k x10 et k x100 donnent le meme KGE, seule
        la reduction des grands lacs porte de l'information). area_lac_km2 : (n_nodes,).
        Poser None retire l'ancrage."""
        if area_lac_km2 is None:
            self._lake_k_anchor = None
            return
        import torch as _t
        A = _t.clamp(_t.as_tensor(area_lac_km2, dtype=_t.float32), min=1e-3)
        self._lake_k_anchor = k0 * _t.clamp((a_ref_km2 / A) ** alpha, max=1.0)

    def set_routing_anchor(self, length_km, slope_frac=None, celerity_ms: float = 1.0,
                           slope_ref=None, k_min_h: float = 0.05,
                           k_max_h: float = 48.0, wave_factor: float = 5.0 / 3.0):
        """Ancre le temps de transfert Muskingum sur la GEOMETRIE du troncon.

        Mesure du 2026-09-14 : la sortie de routage du champ ne s'ecarte pas de son
        initialisation. Sur le Saguenay, K vaut 23,96 h en mediane avec un ecart-type de
        0,3 h sur 2 212 troncons, et x vaut 0,202 a 0,006 pres : les deux parametres sont
        constants sur toute la region. La cause est visible dans les poids : la ligne de
        `fc_out` qui les produit a une norme de 0,058 contre 0,878 pour la conductivite a
        saturation, et son entree brute a un ecart-type de 0,021 contre 1,68. Le tronc
        differencie pourtant bien les troncons, ses unites cachees ayant un ecart-type de
        0,34. Le routage est donc reste a son point de depart, faute de gradient : la perte
        y est plate, mesuree a 4 pour cent du total le 2026-08-09.

        Or le troncon de RIVIERE median mesure 5,7 km au Saguenay et 3,6 km en Gaspesie,
        une fois ecartes les noeuds de lac, et son temps de parcours physique vaut environ
        une heure a un metre par seconde. L'initialisation constante a 24 h est donc vingt-
        cinq fois trop longue, et la borne basse de 4 h reste quatre fois trop longue pour
        le troncon median : l'optimiseur ne peut pas corriger, meme s'il le voulait.

        L'ancre remplace la constante par L / c, ou la celerite suit l'onde cinematique,
        c = 5/3 v avec v proportionnelle a la racine de la pente selon Manning. Le reseau
        module ensuite autour de cette ancre au lieu de partir d'une valeur unique. Poser
        None retire l'ancrage et restitue exactement le comportement borne d'avant.

        DEUX PRECISIONS POSEES LE 2026-09-15, chacune apres une mesure sur la region.

        La pente disponible est la pente MOYENNE DU VERSANT du sous-bassin, pas celle du
        chenal : sa mediane vaut 6,3 pour cent sur le Saguenay, contre les 0,5 pour cent
        qu'une pente de reference fixe supposait. Le rapport donnait une celerite mediane
        de six metres par seconde, qui n'est pas une riviere, et 198 troncons collaient a
        la borne basse. La pente de reference vaut donc par defaut la MEDIANE des pentes
        fournies : la celerite mediane redevient celle qu'on annonce, et la pente ne fait
        plus que redistribuer autour, ce qui est la seule chose qu'on sache d'elle.

        Un noeud peut porter NaN dans length_km, et il garde alors le parametre borne
        libre. C'est le cas des lacs : leur colonne de longueur porte un perimetre de rive,
        mediane 461 km contre 5,7 km pour un troncon de riviere, et leur attenuation est de
        toute facon portee par le module de lac et ses propres parametres appris.

        length_km : (n_nodes,) longueur du troncon en kilometres, NaN pour non ancre.
        slope_frac : (n_nodes,) pente, sans dimension. None = celerite uniforme.
        celerite_ms : vitesse d'ecoulement a la pente de reference, en metres par seconde.
        pente_ref : pente de reference. None = mediane des pentes fournies.
        """
        if length_km is None:
            self._k_musk_anchor = None
            return
        import torch as _t
        L0 = _t.as_tensor(length_km, dtype=_t.float32)
        free = ~_t.isfinite(L0)
        L = _t.clamp(_t.nan_to_num(L0, nan=1.0), min=0.05) * 1000.0
        if slope_frac is None:
            v = _t.full_like(L, float(celerity_ms))
        else:
            S = _t.clamp(_t.as_tensor(slope_frac, dtype=_t.float32), min=1e-5)
            ref = float(slope_ref) if slope_ref is not None else float(S[~free].median())
            v = celerity_ms * _t.sqrt(S / max(ref, 1e-5))
        c = wave_factor * _t.clamp(v, min=0.05)
        anc = _t.clamp(L / c / 3600.0, min=k_min_h, max=k_max_h)
        self._k_musk_anchor = _t.where(free, _t.full_like(anc, float("nan")), anc)

    def lake_params(self, coords: Tensor, territorial: Tensor) -> tuple[Tensor, Tensor]:
        """Paramètres de lac par nœud (k_lake, beta), bornés physiquement.

        k_lake ∈ [1e-6, 1e-2] (log-uniforme, centre 1e-4), beta ∈ [1.0, 2.5]
        (centre 1.5, tarage type seuil). Requiert predict_lake_params=True.
        """
        if not self.predict_lake_params:
            raise RuntimeError("predict_lake_params=False : pas de tête de lac")
        if self.param_mode == "static":
            raw = self.fc_lake_static.unsqueeze(0).expand(coords.shape[0], -1)
        else:
            raw = self.fc_lake(self._trunk(coords, territorial))
        # k_lake : log-uniforme centré sur l'ANCRE ; raw=0 → ancre. Par défaut 1e-4
        # (littérature). Avec set_lake_anchor(), l'ancre devient k0*(A_ref/A) : la loi du
        # seuil Q = C*L*h^1.5, égalée à la forme implémentée Q = k*(S/A)^beta*A avec
        # beta=1.5, donne k = C*L/A, et la mesure du 5 août désigne l'exposant 1, soit une
        # largeur d'exutoire fixée par le chenal de sortie et non par l'étendue du lac.
        # Motif : laissée LIBRE, la tête apprend sur 2000-2018 une direction qui ne
        # transfère pas (+0.002 hors échantillon sur OUTV) alors que la même contrainte
        # imposée en inférence rapporte +0.026. On ancre donc, et la tête module autour.
        _anc = getattr(self, "_lake_k_anchor", None)
        log_anc = math.log(float(settings.get("routed_lakes.k_default"))) if _anc is None else torch.log(_anc.to(raw.device))
        # Borne DOUCE en log entre 1e-6 et 1e-2 (2026-10-01, routed_lakes.k_bounds) : sigmoide centree sur
        # l'ancre, pente 0,5 au centre comme l'ancienne loi exp(clamp(0,5 x + log ancre)), sans plancher sans gradient.
        _klo, _khi = settings.get("routed_lakes.k_bounds")
        _llo, _lhi = math.log(_klo), math.log(_khi)
        _u = torch.clamp((torch.as_tensor(log_anc, device=raw.device, dtype=raw.dtype) - _llo) / (_lhi - _llo), 1e-4, 1.0 - 1e-4)
        log_k = _llo + (_lhi - _llo) * torch.sigmoid(0.5 * raw[:, 0] / ((_lhi - _llo) * _u * (1.0 - _u)) + torch.log(_u / (1.0 - _u)))
        k_lake = torch.exp(log_k)
        # beta : [1.0, 2.5] (routed_lakes.beta_bounds), centré à 1.5 (routed_lakes.beta_default) pour raw=0 :
        # lo + (hi - lo) s = centre, s = (centre - lo)/(hi - lo), décalage logit(s) = log((centre - lo)/(hi - centre)).
        _blo, _bhi = settings.get("routed_lakes.beta_bounds")
        _b0 = float(settings.get("routed_lakes.beta_default"))
        beta = _blo + (_bhi - _blo) * torch.sigmoid(raw[:, 1] + math.log((_b0 - _blo) / (_bhi - _b0)))
        return k_lake, beta

    def set_prior(self, key: str, center, sigma: float, offset=None) -> None:
        """Pose un prior par troncon sur une sortie : centre (n_nodes,), ecart-type en logarithme,
        et decalage de la sortie brute (n_nodes,) qui conserve les valeurs au moment de l'adoption.

        Tampons PERSISTANTS : le point de reprise les porte, et un modele affine sous prior se
        reevalue avec les memes centres et decalages qu'a l'entrainement. Un modele neuf les
        enregistre avant de charger un point de reprise qui les contient.
        """
        if key not in PRIOR_KEYS:
            raise KeyError(f"prior : sortie {key} inconnue ; attendu l'une de {PRIOR_KEYS}")
        c = torch.as_tensor(np.asarray(center), dtype=torch.float32)
        if not bool(torch.isfinite(c).all()) or not bool((c > 0).all()):
            raise ValueError(f"prior de {key} : il faut un centre fini et positif partout")
        if key in VG_DIRECT_FIELDS:
            # Centre ramene dans la plage declaree de la sortie : n = 1,09 des argiles de Carsel et Parrish est sous la borne de 1,1 ; hors
            # de la plage, la sortie partirait collee a sa borne, sans gradient, et le rappel la tiendrait contre elle.
            c = torch.clamp(c, *self.bounds[key][:2])
        if getattr(self, "priors", None) is None:
            self.priors = {}
        dev = next(self.parameters()).device
        o = np.asarray(offset if offset is not None else np.zeros(len(c)))
        for k, v in ((f"_pr_c_{key}", c), (f"_pr_s_{key}", torch.tensor(float(sigma))), (f"_pr_o_{key}", torch.as_tensor(o, dtype=torch.float32))):
            if hasattr(self, k):
                delattr(self, k)
            self.register_buffer(k, v.clone().to(dev), persistent=True)
        self.priors[key] = float(sigma)

    def adopt_priors(self, coords: Tensor, territorial: Tensor, priors: dict, preserve: bool = True, start_at_center: tuple = ()) -> dict:
        """Pose les priors et, si `preserve`, choisit les decalages qui conservent exactement les
        valeurs que le champ produit AUJOURD'HUI sur ce domaine : rien ne bouge au depart, et seul
        l'optimiseur, tire par la perte et retenu par la penalite, deplace ensuite le sol.
        Retourne, par cle, la deviation standardisee mediane et son 90e centile au depart."""
        before = raw = None
        if preserve:
            with torch.no_grad():
                before = self.forward(coords, territorial)
                raw = self.fc_out(self._trunk(coords, territorial))
        field_names = [f.name for f in _dc_fields(SpatialParams)][:SpatialParams.N_PARAMS]
        col = {n: i for i, n in enumerate(field_names)}
        carryover = {}
        for key, (center, sigma) in priors.items():
            offset = None
            if key in start_at_center:
                # Depart AU CENTRE : le decalage annule la sortie brute, z vaut zero et la valeur
                # est celle du prior ; sert quand le centre est une grandeur que le modele charge
                # n'a jamais vue (2026-10-27).
                if raw is None:
                    with torch.no_grad():
                        raw = self.fc_out(self._trunk(coords, territorial))
                offset = (-raw[:, col[key.replace("_frac", "")]]).float().cpu().numpy()
                carryover[key] = (0.0, 0.0)
            elif preserve:
                if key.startswith(("porosity_", "theta_fc_frac_", "theta_wp_frac_")):
                    field_name, layer = key.rsplit("_", 1)
                    if field_name == "porosity":
                        current = getattr(before, f"porosity_{layer}")
                    elif field_name == "theta_fc_frac":
                        current = getattr(before, f"theta_fc_{layer}") / getattr(before, f"porosity_{layer}")
                    else:
                        current = getattr(before, f"theta_wp_{layer}") / getattr(before, f"theta_fc_{layer}")
                else:
                    current = getattr(before, key)
                c = torch.as_tensor(np.asarray(center), dtype=torch.float64, device=current.device)
                z0 = torch.log(current.double() / c) / float(sigma)
                # La colonne brute des fractions porte le nom de la grandeur (theta_fc_1), pas de la fraction.
                offset = (z0 - raw[:, col[key.replace("_frac", "")]].double()).float().cpu().numpy()
                carryover[key] = (float(z0.abs().median()), float(z0.abs().quantile(0.9)))
            self.set_prior(key, center, sigma, offset)
        return carryover

    def deviation_prior_loss(self, mode: str | None = None) -> Tensor:
        """Penalite des priors, lue sur le dernier appel du champ, moyenne sur les sorties centrees.

        Trois modes, le vocabulaire de MOD16 et de GRACE (2026-10-26) :
        - "level" : deviation standardisee z au carre ; le niveau de la carte compte ;
        - "anomaly" : z moins sa moyenne sur le domaine, au carre ; le NIVEAU d'ensemble reste libre
          et vient des observations, seuls les contrastes entre troncons sont tires vers la carte ;
        - "shape" : log du parametre et log du centre, chacun centre et reduit par son ecart-type sur
          le domaine ; niveau et amplitude libres, seul le motif spatial compte.
        `mode` absent : le reglage `priors.mode`."""
        z = getattr(self, "_last_z", None) or {}
        if not z:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        if mode is None:
            from meandre.utils import settings as _settings
            mode = _settings.get("priors.mode")
        from meandre.utils import settings as _settings
        level_keys = set((_settings.get("priors.level_keys") or "").replace(" ", "").split(",")) - {""}
        terms = []
        for k, v in z.items():
            mode_k = "level" if k in level_keys else mode
            if mode_k == "level":
                terms.append((v ** 2).mean())
            elif mode_k == "anomaly":
                terms.append(((v - v.mean()) ** 2).mean())
            elif mode_k == "shape":
                s = float(getattr(self, f"_pr_s_{k}"))
                lc = torch.log(getattr(self, f"_pr_c_{k}").to(v.device))
                lp = lc + s * v
                zp = (lp - lp.mean()) / lp.std().clamp(min=1e-6)
                zc = (lc - lc.mean()) / lc.std().clamp(min=1e-6)
                terms.append(((zp - zc) ** 2).mean())
            else:
                raise ValueError(f"priors.mode inconnu : {mode!r} ; attendu level, anomaly ou shape")
        return torch.stack(terms).mean()

    def set_node_bounds(self, field_name: str, lo: Tensor, hi: Tensor) -> None:
        """Bornes PAR TRONCON d'une sortie en log (conductivites), tirees de la pedologie.

        Les bornes uniques (0,0003 a 55 m/j) laissaient le champ apprendre les conductivites a
        l'envers de la texture : 0,43 m/j en surface sur l'argile de la Monteregie, 0,028 sur
        le till sableux de l'Outaouais (R349). `lo` et `hi` sont des tenseurs (n_nodes,) en
        unites de la sortie ; la valeur de texture est leur moyenne geometrique.
        """
        if field_name not in FIELD_BOUNDS or len(FIELD_BOUNDS[field_name]) < 3 or FIELD_BOUNDS[field_name][2] != "log":
            raise KeyError(f"bornes par troncon : sortie {field_name} inconnue ou non logarithmique")
        lo = torch.as_tensor(lo, dtype=torch.float32); hi = torch.as_tensor(hi, dtype=torch.float32)
        if not bool((hi > lo).all()) or not bool((lo > 0).all()):
            raise ValueError(f"bornes par troncon de {field_name} : il faut 0 < lo < hi partout")
        if getattr(self, "node_bounds", None) is None:
            self.node_bounds = set()
        dev = next(self.parameters()).device
        # Tampons non persistants : relus par leur nom a chaque appel, pour suivre `.to(device)`.
        for k, v in ((f"_nb_lo_{field_name}", lo), (f"_nb_hi_{field_name}", hi)):
            if hasattr(self, k):
                delattr(self, k)
            self.register_buffer(k, v.clone().to(dev), persistent=False)
        self.node_bounds.add(field_name)

    def _apply_constraints(self, raw: Tensor) -> SpatialParams:
        """Map raw network outputs to physically plausible ranges.

        Uses sigmoid parameterization: lo + (hi-lo) * sigmoid(x).
        Max gradient at x=0 is (hi-lo)/4, which is much better than the old
        tanh(x*0.3) approach that had max gradient of 0.3*half_range.

        Key constraint: theta_wp < theta_fc < porosity is enforced by
        parameterizing theta_fc and theta_wp as fractions of porosity.
        """
        import math

        B = self.bounds

        NB = getattr(self, "node_bounds", None) or set()

        def bounded(x, lo, hi, field_name=None, key=None):
            """Sigmoid-bounded: lo + (hi-lo) * sigmoid(x). Max grad = (hi-lo)/4."""
            return lo + (hi - lo) * torch.sigmoid(x)

        self._last_z = {}

        def bound(field_name, x, key=None):
            """Sortie bornee doucement selon la table : lineaire, ou logarithmique si marquee.

            PRIOR PAR TRONCON (etape 3, 2026-10-26) : si `set_prior` a pose un centre pour cette
            sortie (cle = nom, ou nom et couche), la valeur est centre * exp(sigma * z), avec
            z = sortie brute + decalage ; le decalage conserve exactement les valeurs d'un modele
            charge au moment de l'adoption, et z est la deviation standardisee que la penalite tient.

            BORNES PAR TRONCON (2026-10-08, R349) : si `set_node_bounds` a pose des tenseurs pour
            cette sortie, la sigmoide en log est centree sur leur moyenne geometrique (la valeur
            de texture) et bornee par eux ; une sortie brute nulle rend la valeur de texture.
            """
            k = key or field_name
            if k in getattr(self, "priors", {}):
                c = getattr(self, f"_pr_c_{k}").to(x.device)
                s = float(getattr(self, f"_pr_s_{k}"))
                off = getattr(self, f"_pr_o_{k}", None)
                z = x if off is None else x + off.to(x.device)
                self._last_z[k] = z
                lo_s, hi_s = B[field_name][:2] if field_name in VG_DIRECT_FIELDS else prior_safety(k, field_name)
                return torch.clamp(c * torch.exp(s * z), lo_s, hi_s)
            if field_name in NB:
                llo = torch.log(getattr(self, f"_nb_lo_{field_name}")).to(x.device)
                lhi = torch.log(getattr(self, f"_nb_hi_{field_name}")).to(x.device)
                a = _log_slope() / ((lhi - llo) * 0.25)
                return torch.exp(llo + (lhi - llo) * torch.sigmoid(a * x))
            lo, hi = B[field_name][0], B[field_name][1]
            if len(B[field_name]) > 2 and B[field_name][2] == "log10":
                # Sigmoide en log10, pente au centre d'une decade par unite de sortie brute
                # (`field_constraints.log10_slope`) : la sortie se deplace en ordres de grandeur.
                llo, lhi = math.log10(lo), math.log10(hi)
                c = min(max(math.log10(_log_center(field_name)), llo + 1e-6 * (lhi - llo)), lhi - 1e-6 * (lhi - llo))
                u = (c - llo) / (lhi - llo)
                b0 = math.log(u / (1.0 - u))
                a = float(settings.get("field_constraints.log10_slope")) * (float(settings.get("field_constraints.river_bed_slope")) if field_name == "river_bed_factor" else 1.0) / ((lhi - llo) * u * (1.0 - u))
                return torch.pow(10.0, llo + (lhi - llo) * torch.sigmoid(a * x + b0))
            if len(B[field_name]) > 2 and B[field_name][2] == "log":
                # Sigmoide en log : centre et pente au centre de l'ancienne loi exp(0,3 x + log c).
                llo, lhi = math.log(lo), math.log(hi)
                c = min(max(math.log(_log_center(field_name)), llo + 1e-6 * (lhi - llo)), lhi - 1e-6 * (lhi - llo))
                u = (c - llo) / (lhi - llo)
                b0 = math.log(u / (1.0 - u))
                a = _log_slope() / ((lhi - llo) * u * (1.0 - u))
                return torch.exp(llo + (lhi - llo) * torch.sigmoid(a * x + b0))
            return bounded(x, lo, hi, field_name, k)

        cols = [raw[:, i] for i in range(SpatialParams.N_PARAMS)]
        i = 0

        constrained = []
        # K_sat (m/j) : log-normal, centres 0,5 / 0,1 / 0,02 m/j decroissant avec la profondeur.
        for layer in range(3):
            constrained.append(bound(f"K_sat_{layer + 1}", cols[i]))
            i += 1
        porosities = []
        for layer in range(3):
            p = bound("porosity", cols[i], key=f"porosity_{layer + 1}")
            porosities.append(p)
            constrained.append(p)
            i += 1
        # Capacite au champ en fraction de la porosite : garantit theta_fc < porosite.
        theta_fcs = []
        for layer in range(3):
            theta_fc = porosities[layer] * bound("theta_fc_frac", cols[i], key=f"theta_fc_frac_{layer + 1}")
            theta_fcs.append(theta_fc)
            constrained.append(theta_fc)
            i += 1
        # Point de fletrissement en fraction de la capacite au champ : garantit theta_wp < theta_fc.
        for layer in range(3):
            constrained.append(theta_fcs[layer] * bound("theta_wp_frac", cols[i], key=f"theta_wp_frac_{layer + 1}"))
            i += 1
        for field_name in ("C_f", "T_melt", "manning_n", "k_gw", "T_gw", "K_atm", "vg_n"):
            constrained.append(bound(field_name, cols[i])); i += 1
        # K_musk_hours : bornes de MEANDRE_KMUSK, ou ancre geometrique modulee (set_routing_anchor).
        _kanc = getattr(self, "_k_musk_anchor", None)
        if _kanc is None:
            constrained.append(bounded(cols[i], _kmusk()[0], _kmusk()[1])); i += 1
        else:
            _a = _kanc.to(cols[i].device)
            # Modulation de l'ancre bornee doucement entre x exp(-1,5) et x exp(1,5), comme l'ancienne borne dure.
            _mod = torch.exp(1.5 * torch.tanh(cols[i] / 1.5))
            _anc = torch.clamp(torch.nan_to_num(_a, nan=1.0) * _mod, min=1e-4, max=_kmusk()[1])
            # Un noeud a ancre NaN, un lac notamment, garde le parametre borne libre.
            constrained.append(torch.where(torch.isfinite(_a), _anc,
                                           bounded(cols[i], _kmusk()[0], _kmusk()[1]))); i += 1
        for field_name in ("x_musk", "K_c", "Z2", "Z3", "krec", "diff_gel", "fs_neige", "dT_canopee_feu", "dT_canopee_conif", "k_sub", "k_vert_3", "k_lat_3", "c_conn_3", "hillslope_factor", "K_aquifer", "vsa_exponent", "bedrock_depth_factor", "conductivity_decay_length", "rock_layer_thickness") + VG_DIRECT_FIELDS + ("river_bed_factor",):
            constrained.append(bound(field_name, cols[i])); i += 1

        sp = SpatialParams.from_tensor(torch.stack(constrained, dim=-1))
        return self._apply_multipliers(sp)

    def _apply_multipliers(self, sp: SpatialParams) -> SpatialParams:
        """Multiplie chaque champ par son facteur, quand `multiplicateurs` est posé.

        Sert à mesurer la SENSIBILITÉ des observables aux paramètres : un facteur par champ,
        valant un par défaut, donne une dérivée sans dimension, celle de l'observable à une
        variation relative uniforme du champ. Neutre quand l'attribut n'existe pas, ce qui est
        le cas de tout entraînement.
        """
        from dataclasses import replace as _remplace

        # Gel par VALEUR (2026-10-01) : `freeze_outputs` annule les poids d'une ligne de
        # fc_out, ce qui ne gele la sortie qu'en depart a froid ; apres un chargement, la ligne
        # garde ses poids appris et la sortie suit les couches cachees. Ici la carte en vigueur
        # au premier appel est capturee, puis substituee a chaque appel suivant.
        pending = getattr(self, "freeze_on_next_call", None)
        if pending:
            self.frozen_values = {n: getattr(sp, n).detach().clone() for n in pending}
            self.freeze_on_next_call = None
        frozen = getattr(self, "frozen_values", None)
        if frozen:
            for field_name, val in frozen.items():
                if getattr(sp, field_name).shape != val.shape:
                    raise ValueError(f"carte figee de '{field_name}' de forme {tuple(val.shape)}, appel de forme {tuple(getattr(sp, field_name).shape)}")
            sp = _remplace(sp, **frozen)
        # Valeurs imposees par troncon (spatial.imposed_fields, 2026-11-23) : une grandeur calee sur une observation
        # independante du debit remplace la sortie du champ la ou la table porte une valeur, et la laisse ailleurs.
        imposed = getattr(self, "imposed_values", None)
        if imposed:
            replaced = {}
            for field_name, (value, given) in imposed.items():
                field = getattr(sp, field_name, None)
                if field is None:
                    raise AttributeError(f"valeur imposee sur '{field_name}', absent du champ spatial")
                if field.shape != value.shape:
                    raise ValueError(f"carte imposee de '{field_name}' de forme {tuple(value.shape)}, champ de forme {tuple(field.shape)}")
                replaced[field_name] = torch.where(given, value.to(field.dtype), field)
            sp = _remplace(sp, **replaced)
        m = getattr(self, "multipliers", None)
        if not m:
            return sp

        changes = {}
        for field_name, factor in m.items():
            field = getattr(sp, field_name, None)
            if field is None:
                raise AttributeError(f"multiplicateur pose sur '{field_name}', absent du champ spatial")
            changes[field_name] = field * factor
        return _remplace(sp, **changes)


    # ── Recharge : poser ou geler le champ ────────────────────────────────────
    # krec n'est plus la derniere sortie depuis l'ajout des proprietes thermiques
    # (2026-08-27) : l'index est desormais nomme explicitement plutot que deduit d'une
    # position, ce qui evite qu'un ajout futur ne deplace silencieusement le gel de la
    # recharge vers autre chose.
    _IDX_KREC = [f.name for f in _dc_fields(SpatialParams)].index("krec")

    def set_uniform_krec(self, value: float) -> None:
        """Force la recharge a une valeur UNIFORME (m/h) sur tous les noeuds.

        Mode DEGRADE, a n'utiliser que pour les bancs : il annule la variation
        spatiale, qui est justement la raison d'etre du champ. Concretement on met a
        zero les poids de la sortie krec et on porte la valeur dans son biais.
        """
        import math as _m
        i = self._IDX_KREC
        with torch.no_grad():
            self.fc_out.weight[i].zero_()
            self.fc_out.bias[i] = (_m.log(value) - _m.log(KREC_REF)) / 0.3

    def freeze_krec(self) -> None:
        """Exclut la recharge de l'apprentissage, sans geler le reste du champ.

        fc_out est UN seul parametre : on ne peut pas y mettre requires_grad par
        ligne. On annule donc le gradient de la ligne krec par un crochet. Motif : la
        recharge est un LIVRABLE, et le debit seul la pousse aux extremes (banc du
        2026-08-19 : a 5e-5 la nappe fournit 69 % du debit et le KGE tombe a 0.589).
        Quand elle est posee pour des raisons PHYSIQUES, elle doit le rester.
        """
        i = self._IDX_KREC

        def _cut(g):
            g = g.clone()
            g[i] = 0.0
            return g

        self.fc_out.weight.register_hook(_cut)
        self.fc_out.bias.register_hook(_cut)

    def freeze_outputs(self, field_names) -> None:
        """Gèle des sorties NOMMÉES du champ à une valeur uniforme, celle de leur biais.

        Généralise `freeze_krec` (2026-09-28) : les poids de ces lignes de fc_out sont mis à
        zéro, leur gradient est coupé, et la sortie vaut donc partout sa valeur
        d'initialisation. Sert à mesurer ce qu'un champ non identifiable coûte en
        reproductibilité, par exemple le routage de Muskingum qu'une seule station
        d'exutoire ne peut pas séparer entre retard et atténuation.
        """
        all_items = [f.name for f in _dc_fields(SpatialParams)]
        idx = [all_items.index(n) for n in field_names]
        with torch.no_grad():
            for i in idx:
                self.fc_out.weight[i].zero_()

        def _cut(g):
            g = g.clone()
            g[idx] = 0.0
            return g

        self.fc_out.weight.register_hook(_cut)
        self.fc_out.bias.register_hook(_cut)

    def boundary_regularization(
        self,
        coords: Tensor,
        territorial: Tensor,
        sat_threshold: float = 0.8,
    ) -> Tensor:
        """Soft-hinge anti-saturation prior on sigmoid-bounded raw outputs.

        Zero penalty inside [σ=0.2, σ=0.8] (with threshold=0.8); rises quadratically
        only when sigmoid output exits the safe band. Contrast with the previous
        ``(2σ-1)⁴`` form, which was quartic everywhere on (-1, 1) and effectively a
        pull-to-center prior — it suppressed spatial variance even before
        saturation. The hinge form lets the NeRF freely explore the middle band
        while still pushing back against true saturation.

        Unbounded (exp-constrained) columns are not penalised here — that role is
        played by ``physical_prior_loss`` which already pulls log(K_sat), log(k_gw)
        toward literature targets.
        """
        enc = self.coord_enc(self._project_coords(coords))
        x0 = torch.cat([enc, territorial], dim=-1)
        h = torch.nn.functional.silu(self.fc1(x0))
        h = torch.cat([h, x0], dim=-1)
        h = torch.nn.functional.silu(self.fc2(h))
        raw = self.fc_out(h)

        # Colonnes bornees par une sigmoide lineaire, designees par leur NOM : la liste etait
        # une suite d'indices, que tout retrait de sortie aurait decalee sans bruit.
        names = [f.name for f in _dc_fields(SpatialParams)]
        sig_names = [n for n in names if n.startswith(("porosity_", "theta_fc_", "theta_wp_"))] + ["C_f", "T_melt", "manning_n", "T_gw", "K_atm", "vg_n", "K_musk_hours", "x_musk", "K_c", "Z2", "Z3"]
        sig_cols = [names.index(n) for n in sig_names]
        sig = torch.sigmoid(raw[:, sig_cols])
        # |2σ-1| ∈ [0, 1]. Hinge active only when this exceeds sat_threshold.
        excess = torch.clamp(torch.abs(2.0 * sig - 1.0) - sat_threshold, min=0.0)
        return (excess ** 2).mean()

    def physical_prior_loss(self, params: SpatialParams) -> Tensor:
        """Soft L2 penalty pulling the SPATIAL MEAN toward literature targets.

        PRIOR SUR LA MOYENNE, PAS PAR NŒUD (revue 2026-07-01) : l'ancienne forme
        ``((p - c)**2).mean()`` se décompose en (p_bar - c)² + Var(p) — elle
        pénalisait DIRECTEMENT la variance spatiale, au même poids que le biais
        de moyenne. Structurellement anti-NeRF : cause mathématique du collapse
        de k_gw/f_vert/vg_n/frost_alpha (CV ~0.002-0.005). La forme
        ``(p.mean() - c)**2`` ancre la climatologie du champ et laisse la
        différenciation spatiale libre.

        Cibles : ``self._prior_targets`` (résolues par init_from_literature,
        overrides [literature_prior] de la config inclus) — une seule source de
        vérité, plus de contradictions init/prior.
        """
        import math
        device = params.K_sat_1.device
        loss = torch.tensor(0.0, device=device)
        t = getattr(self, "_prior_targets", None) or {}
        def tg(key, fallback):
            return float(t.get(key, fallback))

        def wt(key):
            """Poids relatif du terme, declare dans [physical_prior_weights]."""
            return float(settings.get(f"physical_prior_weights.{key}"))

        # K_sat en log-espace (moyenne du log = médiane géométrique du champ)
        for k, key, fb in [(params.K_sat_1, "K_sat_1", 0.08),
                           (params.K_sat_2, "K_sat_2", 0.04),
                           (params.K_sat_3, "K_sat_3", 0.015)]:
            loss = loss + ((torch.log(k + 1e-8).mean() - math.log(tg(key, fb))) ** 2) * wt("K_sat")

        # Porosity (cibles par couche, alignées init)
        for p, key, fb in [(params.porosity_1, "porosity_1", 0.46),
                           (params.porosity_2, "porosity_2", 0.44),
                           (params.porosity_3, "porosity_3", 0.42)]:
            loss = loss + ((p.mean() - tg(key, fb)) ** 2) * wt("porosity")

        # C_f (aligné init Hock 4.5, plus 3.0)
        loss = loss + ((params.C_f.mean() - tg("C_f", 4.5)) ** 2) * wt("C_f")

        # T_melt
        loss = loss + ((params.T_melt.mean() - tg("T_melt", -0.5)) ** 2) * wt("T_melt")
        # Retards de canopee : prior FAIBLE (poids 0.1 contre 0.5 pour T_melt), parce
        # que les deux calages d'Hydrotel s'accordent sur l'ORDRE mais pas du tout sur
        # l'amplitude. L'ordre est deja garanti par la construction (offsets bornes
        # positifs, empiles) ; ce terme ne sert qu'a eviter la derive vers les bornes
        # en debut d'entrainement, pas a imposer une valeur.
        loss = loss + ((params.dT_canopee_feu.mean() - tg("dT_canopee_feu", 1.0)) ** 2) * wt("dT_canopee")
        loss = loss + ((params.dT_canopee_conif.mean() - tg("dT_canopee_conif", 1.0)) ** 2) * wt("dT_canopee")

        # vg_n
        loss = loss + ((params.vg_n.mean() - tg("vg_n", 1.5)) ** 2) * wt("vg_n")

        # Facteur sur la profondeur du roc (2026-11-27) : moyenne du logarithme rappelee vers 0, la carte de Shangguan et al. (2017) ;
        # la differenciation entre troncons reste libre. Sans effet si column.bedrock_depth_table n'est pas pose.
        if settings.get("column.bedrock_depth_table") and getattr(params, "bedrock_depth_factor", None) is not None:
            loss = loss + (torch.log(params.bedrock_depth_factor).mean() ** 2) * wt("bedrock_depth_factor")
        # Facteur du lit (2026-12-03) : moyenne du logarithme rappelee vers le centre declare ; la differenciation entre troncons reste libre.
        if settings.get("column.river_bed_learned") and getattr(params, "river_bed_factor", None) is not None:
            loss = loss + ((torch.log(params.river_bed_factor) - math.log(_log_center("river_bed_factor"))).mean() ** 2) * wt("river_bed_factor")

        # k_gw récession (log-espace)
        loss = loss + ((torch.log(params.k_gw + 1e-8).mean() - math.log(tg("k_gw", 0.02))) ** 2) * wt("k_gw")

        # krec, drainage profond de la couche 3 (log-espace, comme k_gw).
        #
        # OPT-IN (`prior_on_krec`), et c'est délibéré : quand krec est imposé par le
        # calage Hydrotel, la sortie du NeRF n'est PAS utilisée (le calage est fusionné
        # par-dessus dans la colonne), donc l'ancrer tirerait un paramètre mort et
        # changerait la perte sans changer la physique. Le drapeau n'est levé que quand
        # krec est réellement libre.
        #
        # POURQUOI IL EN FAUT UN (Essi, 2026-08-22 : « krec devrait être dans le nerf »).
        # krec EST une sortie du champ, mais rien ne l'ancrait : le prior tient k_gw et
        # pas lui. Libre, il n'a donc que le débit pour juge, et le débit seul le pousse
        # à zéro (R11) -- d'où le réflexe de le geler, qui est le mauvais remède : geler
        # une propriété du sous-sol la rend uniforme sur toute une région, interdit de
        # suivre la géologie et de répondre à un changement d'occupation du territoire.
        # Ancrer la MOYENNE en laissant la variation spatiale libre est le même
        # traitement que k_gw, et c'est ce que la forme (p.mean() - c)^2 permet.
        #
        # LA CIBLE. À saturation q3 = krec x z3 x theta ; avec z3 = 2.65 m et theta = 0.40,
        # KREC_REF = 2e-5 m/h donne ~0.51 mm/j, soit ~34 % d'un écoulement de 549 mm/an.
        # L'indice de débit de base des bassins boréaux québécois se situe entre 0.4 et
        # 0.6, donc la cible est du bon ordre, légèrement conservatrice. À comparer au
        # calage Hydrotel, 1.3e-7, qui donne 0.0036 mm/j : un robinet fermé.
        if getattr(self, "prior_on_krec", False) and hasattr(params, "krec"):
            loss = loss + ((torch.log(params.krec + 1e-12).mean()
                            - math.log(tg("krec", KREC_REF))) ** 2) * wt("krec")

        # PLAFOND DE PERCOLATION DU SUBSTRATUM : ancrage de la MOYENNE SEULE, comme krec
        # et k_gw. Opt-in par `prior_on_k_sub`.
        #
        # UNE PREMIÈRE VERSION AJOUTAIT UN TERME DE VARIANCE SPATIALE, retiré le jour même.
        # C'était exactement la forme que la revue du 2026-07-01 a diagnostiquée et enlevée :
        # `((p - c)**2).mean()` se décompose en (p_bar - c)² + Var(p), pénalise donc la
        # différenciation du champ au même poids que le biais de moyenne, et c'est la cause
        # mathématique du collapse de k_gw, f_vert, vg_n et frost_alpha. Le motif invoqué,
        # 3412 tronçons pour 16 stations et 27 puits, est réel mais ne se traite PAS ainsi :
        # la réponse du projet à un paramètre non identifiable est de le mesurer ailleurs ou
        # de le tenir uniforme, jamais d'écraser la variance du champ.
        if getattr(self, "prior_on_k_sub", False) and hasattr(params, "k_sub"):
            loss = loss + ((torch.log(params.k_sub + 1e-12).mean()
                            - math.log(tg("k_sub", KSUB_REF))) ** 2)                 * float(getattr(self, "poids_k_sub", wt("k_sub")))

        # K_c (aligné sur la cible d'init, ex. 0.6 via [literature_prior])
        if hasattr(params, 'K_c'):
            loss = loss + ((params.K_c.mean() - tg("K_c", 1.0)) ** 2) * wt("K_c")

        return loss

    def param_diversity_loss(self, params: SpatialParams, cv_target: float = 0.12) -> Tensor:
        """Anti-collapse : pénalise un coefficient de variation spatial INFÉRIEUR
        à ``cv_target`` pour les paramètres clés.

        Diagnostic 2026-06-12 : sur le bassin open-data le NeRF collapse vers des
        params quasi uniformes (CV 0.006-0.09 vs 0.2-0.47 sur PHYSITEL), incapable
        de reproduire l'hétérogénéité du ruissellement. ``physical_prior_loss``
        aggrave en tirant chaque nœud vers une cible scalaire uniforme.

        Plancher souple (relu) : la perte est nulle dès que CV ≥ cv_target — on ne
        RÉCOMPENSE jamais la variance (pas de dérive vers du bruit / des outliers),
        on combat seulement l'effondrement. La perte Q + les features façonnent OÙ
        va la variance ; ce terme garantit seulement qu'elle existe. K_sat/k_gw
        (log-distribués) sont mesurés en espace log pour ne pas laisser quelques
        nœuds extrêmes satisfaire le plancher à bon compte.
        """
        eps = 1e-8
        loss = torch.tensor(0.0, device=params.K_sat_1.device)
        log_keys = ("K_sat_1", "K_sat_2", "K_sat_3", "k_gw")
        lin_keys = ("K_c",)
        n = 0
        # Charnière LINÉAIRE (pas au carré) : gradient constant fort tant que
        # cv < cv_target, nul au-dessus. Le carré s'annulait trop vite pour des
        # params très collapsés (cv~0.006 → perte ~0.0001/param, négligeable).
        for k in log_keys:
            if not hasattr(params, k):
                continue
            v = torch.log(torch.clamp(getattr(params, k), min=eps))
            cv = v.std() / (v.abs().mean() + eps)
            loss = loss + torch.clamp(cv_target - cv, min=0.0)
            n += 1
        for k in lin_keys:
            if not hasattr(params, k):
                continue
            v = getattr(params, k)
            cv = v.std() / (v.abs().mean() + eps)
            loss = loss + torch.clamp(cv_target - cv, min=0.0)
            n += 1
        return loss / max(n, 1)
