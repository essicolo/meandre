"""Colonne verticale FIDÈLE Hydrotel — orchestrateur natif méandre (Phase A).

Chaîne, dans l'ordre EXACT d'Hydrotel (cf BV3C2::Calcule), les modules clonés et
validés un à un contre le C++ (meandre/hydrotel/, Phase B) :

  forçage → split pluie/neige → FONTE NEIGE (degré-jour modifié)
         → GEL RANKINEN (profil de température → profondeur de gel)
         → ETP de Penman-Monteith
         → ETR par couche (CalculeEtr : sol nu Beer + transpiration racine×θ)
         → BILAN SOL BV3C2 (cascade saturation + split occupation fsa/fse/fsi,
           porte gel alimentée par RANKINEN)
         → MILIEU HUMIDE ISOLÉ (réservoir SWAT, optionnel par nœud)
         → production_surf/hypo/base (mm) = apport latéral au routage.

Tout est vectorisé sur les nœuds et différentiable. Les paramètres statiques par
nœud (texture, occupation, profondeurs, params neige/gel/wetland) sont posés une
fois via set_static() ; le sous-ensemble apprenable sera fourni par le NeRF en
Phase A (TODO ci-dessous). Ceci est le SQUELETTE : structure + forward complet
qui tourne ; le câblage NeRF/territorial et l'intégration dans model.py suivent.

DÉCISIONS Phase A (paramètres du constructeur) :
  - use_frost : gel RANKINEN actif (amélioration méandre ; Hydrotel SLSO l'a OFF)
    → alimente la porte gel du sol (remplace le frost.py problématique).
"""
from __future__ import annotations
import math
import os

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from meandre.utils import settings
from meandre.utils.state import HydroState
from meandre.hydrotel.snow import DegreJourModifie, init_ce, init_state as snow_init_state
from meandre.hydrotel.frost import Rankinen, n_intervalles
from meandre.hydrotel.et import calcule_etr
from meandre.hydrotel.bv3c2 import BV3C2Clone, make_params, SOIL_TEXTURES
from meandre.hydrotel.wetland import init_wetland_geom, calcul_milieu_humide_isole, capped_wetland_demand
from meandre.vertical.aquifer import AquiferModule


def _interp1d(x, xp, fp):
    """Interpolation linéaire 1D torch reproduisant np.interp (xp croissant,
    clampé aux bords). x : tenseur 0-dim. Sans .item()/float() → pas de synchro
    GPU, compilable. Remplace le np.interp par pas de temps de la phénologie."""
    i = torch.searchsorted(xp, x.reshape(1), right=True).clamp(1, xp.numel() - 1)[0]
    x0, x1, y0, y1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    y = torch.where(x <= xp[0], fp[0], y)
    return torch.where(x >= xp[-1], fp[-1], y)


_HILLSLOPE_LENGTH_CACHE: dict = {}
_MISSING_REPORTED: set = set()


def _lookup(table, median, keys, setting_key, path):
    """Valeurs d'une table par troncon pour les cles donnees. Un troncon absent prend la mediane de la table sous
    column.auxiliary_table_missing = median (defaut, annonce une fois par table et par domaine) et arrete sous « error »."""
    values = [table.get(k) for k in keys]
    missing = sum(v is None for v in values)
    if missing:
        mode = settings.get("column.auxiliary_table_missing")
        if mode == "error":
            raise ValueError(f"{setting_key} : {missing} troncons sur {len(keys)} absents de {path}")
        if mode != "median":
            raise ValueError(f"column.auxiliary_table_missing inconnu : {mode!r} (attendu median ou error)")
        if (path, len(keys)) not in _MISSING_REPORTED:
            print(f"[tables] {setting_key} : {missing} troncons sur {len(keys)} absents de la table, mis a sa mediane {median:.3g}")
            _MISSING_REPORTED.add((path, len(keys)))
    return [median if v is None else v for v in values]


def hillslope_length_at(node_coords):
    """Longueur de versant (m) de chaque troncon, lue dans groundwater.hillslope_length_table et appariee aux
    coordonnees [lon, lat] arrondies a 1e-4 degre ; un troncon absent ou un lac prend la mediane de la table."""
    import numpy as np
    import pandas as pd
    path = settings.get("groundwater.hillslope_length_table")
    if not path:
        raise ValueError("groundwater.dupuit_boussinesq demande groundwater.hillslope_length_table")
    path = os.path.expandvars(str(path).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if path not in _HILLSLOPE_LENGTH_CACHE:
        t = pd.read_parquet(path, columns=["lon", "lat", "longueur_versant_grhq_m"])
        t = t[np.isfinite(t["longueur_versant_grhq_m"].to_numpy())]
        keys = np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)
        _HILLSLOPE_LENGTH_CACHE[path] = (dict(zip(keys.tolist(), t["longueur_versant_grhq_m"].to_numpy().tolist())), float(t["longueur_versant_grhq_m"].median()))
    table, median = _HILLSLOPE_LENGTH_CACHE[path]
    c = node_coords.detach().cpu().double().numpy()
    keys = np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)
    return torch.tensor(_lookup(table, median, keys.tolist(), "groundwater.hillslope_length_table", path), dtype=torch.float32)

_INITIAL_DEPTH_CACHE: dict = {}


def initial_water_table_depth_at(node_coords):
    """Profondeur de départ de la nappe (m) de chaque troncon, lue dans groundwater.initial_depth_table et appariee aux
    coordonnees [lon, lat] arrondies a 1e-4 degre ; NaN pour un troncon absent de la table."""
    import numpy as np
    import pandas as pd
    path = os.path.expandvars(str(settings.get("groundwater.initial_depth_table")).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if path not in _INITIAL_DEPTH_CACHE:
        t = pd.read_parquet(path, columns=["lon", "lat", "water_table_depth_m"])
        keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
        _INITIAL_DEPTH_CACHE[path] = dict(zip(keys, t["water_table_depth_m"].tolist()))
    table = _INITIAL_DEPTH_CACHE[path]
    c = node_coords.detach().cpu().double().numpy()
    keys = (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist()
    return torch.tensor([table.get(k, float("nan")) for k in keys], dtype=torch.float64)


_ROCK_CACHE: dict = {}
# Plancher de la fraction de sol fsa dans les divisions qui rapportent une hauteur du troncon a la surface de sol (ETR, prelevement souterrain, infiltration du milieu humide) ; le bilan du pilote (meandre/run/water_balance.py) rapporte l'eau du sol au troncon avec le meme plancher.
SOIL_FRACTION_FLOOR = 1e-3
_BEDROCK_CACHE: dict = {}


def bedrock_depth_at(node_coords):
    """Profondeur du roc (m) de chaque troncon, lue dans column.bedrock_depth_table (colonnes lon, lat, depth_to_bedrock_m ;
    experiments/bedrock-depth/build_depth_to_bedrock.py, carte de Shangguan et al. 2017) et appariee aux coordonnees [lon, lat]
    arrondies a 1e-4 degre ; un troncon absent prend la mediane de la table."""
    import numpy as np
    import pandas as pd
    path = os.path.expandvars(str(settings.get("column.bedrock_depth_table")).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if path not in _BEDROCK_CACHE:
        t = pd.read_parquet(path, columns=["lon", "lat", "depth_to_bedrock_m"])
        keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
        _BEDROCK_CACHE[path] = (dict(zip(keys, t["depth_to_bedrock_m"].tolist())), float(t["depth_to_bedrock_m"].median()))
    table, median = _BEDROCK_CACHE[path]
    c = node_coords.detach().cpu().double().numpy()
    return torch.tensor(_lookup(table, median, (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist(), "column.bedrock_depth_table", path), dtype=torch.float32)


_RIVER_HAND_CACHE: dict = {}


def river_bed_hand_at(node_coords):
    """Hauteur moyenne au-dessus du drainage (m) de chaque troncon, lue dans column.river_bed_hand_table (colonnes lon, lat,
    river_depth_m ; experiments/topographic-index/build_river_depth_table.py) et appariee aux coordonnees [lon, lat] arrondies a
    1e-4 degre ; un troncon absent suit column.auxiliary_table_missing (2026-12-01)."""
    import numpy as np
    import pandas as pd
    path = settings.get("column.river_bed_hand_table")
    if not path:
        raise ValueError("column.river_bed_depth = hand_plus_channel demande column.river_bed_hand_table")
    path = os.path.expandvars(str(path).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if path not in _RIVER_HAND_CACHE:
        t = pd.read_parquet(path, columns=["lon", "lat", "river_depth_m"])
        t = t[np.isfinite(t["river_depth_m"].to_numpy())]
        keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
        _RIVER_HAND_CACHE[path] = (dict(zip(keys, t["river_depth_m"].tolist())), float(t["river_depth_m"].median()))
    table, median = _RIVER_HAND_CACHE[path]
    c = node_coords.detach().cpu().double().numpy()
    return torch.tensor(_lookup(table, median, (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist(), "column.river_bed_hand_table", path), dtype=torch.float32)


def layers_to_bedrock(z1, z2, z3, depth):
    """Epaisseurs des trois couches quand le profil descend jusqu'au roc (column.bedrock_depth_table, 2026-11-27).
    Roc plus profond que les trois couches apprises : couches 1 et 2 inchangees, la couche 3 descend jusqu'au roc.
    Roc moins profond : les trois epaisseurs apprises sont reduites dans la meme proportion, leur somme vaut la profondeur
    du roc. Les deux regles se rejoignent quand la profondeur du roc egale la somme apprise : aucune constante, aucun saut."""
    learned = z1 + z2 + z3
    deep = depth >= learned
    scale = depth / torch.clamp(learned, min=1e-6)
    return (torch.where(deep, z1, z1 * scale), torch.where(deep, z2, z2 * scale), torch.where(deep, depth - z1 - z2, z3 * scale))


def compartment_bounds(z1, z2, z3, n_slices):
    """Haut et bas (m sous la surface, (M, 1 + N)) de la couche 1 puis des N tranches egales du sol profond, d'epaisseur (Z2 + Z3) / N."""
    dz = (z2 + z3) / n_slices
    i = torch.arange(n_slices + 1, device=z1.device, dtype=z1.dtype)
    edges = torch.cat([torch.zeros_like(z1)[:, None], z1[:, None] + i[None, :] * dz[:, None]], dim=1)
    return edges[:, :-1], edges[:, 1:]


def intercept_snow(stored, snow, f_forest, rain_capacity, tmax, snow_capacity_mm, unloading_per_day):
    """Neige interceptee par le couvert forestier (mm du troncon). Chargement de Hedstrom et Pomeroy (1998), I <- I + (I_max - I)(1 - exp(-f S / I_max)),
    I_max = f x snow_capacity_mm, f la fraction forestiere, S la neige du jour ; puis la part du reservoir au-dela de la capacite de pluie tombe au sol,
    entiere si tmax > 0 degre, sinon au taux unloading_per_day. Rend (reservoir, neige qui atteint le sol) ; la masse se conserve :
    reservoir + neige au sol = reservoir de la veille + neige du jour."""
    s_max = f_forest * snow_capacity_mm
    room = torch.clamp(s_max - stored, min=0.0)
    caught = room * -torch.expm1(-f_forest * snow / torch.clamp(s_max, min=1e-9))
    caught = torch.where(s_max > 0.0, torch.minimum(caught, snow), torch.zeros_like(caught))
    stored = stored + caught
    excess = torch.clamp(stored - rain_capacity, min=0.0)
    rate = torch.where(tmax > 0.0, torch.ones_like(tmax), torch.full_like(tmax, unloading_per_day))
    unloaded = excess * rate
    return stored - unloaded, snow - caught + unloaded


def withdraw_from_layer3(theta3, theta_r3, z3, fsa, withdrawal_mm, on_reach_area):
    """Prelevement (negatif) ou rejet (positif) souterrain pris dans l'eau de la couche 3 du profil jusqu'au roc. withdrawal_mm est une hauteur
    sur l'aire locale du troncon (mm/j) ; theta3 une teneur par unite de surface de sol, sur l'epaisseur z3 (m). Sous on_reach_area, la hauteur
    est divisee par la fraction de sol fsa, et l'eau disponible au-dessus de theta_r3 multipliee par fsa : le troncon perd exactement le
    prelevement, borne par cette eau. Sinon (modele anterieur) le troncon n'en perd que fsa fois. Rend (theta3, hauteur prise en mm du troncon
    sous on_reach_area, de sol sinon)."""
    z3_mm = z3 * 1000.0
    if on_reach_area:
        z3_mm = z3_mm * torch.clamp(fsa, min=SOIL_FRACTION_FLOOR)
    available = torch.clamp(theta3 - theta_r3, min=0.0) * z3_mm
    taken = torch.maximum(withdrawal_mm, -available)
    return theta3 + taken / z3_mm, taken


def saturated_below_bed(slices, z1, z2, z3, bed_depth, thetas):
    """Teneurs de depart des tranches saturees sous le lit de la riviere (column.cold_start_saturated_below_bed, 2026-12-01).
    Sous le lit, l'eau ne s'ecoule pas vers le troncon et la base est fermee : a l'equilibre, cette partie du profil est saturee. Partir
    de 0,9 de la porosite obligeait la mise a l'equilibre a la remplir par la seule percolation, plus de 50 cycles annuels au Saint-Laurent
    sud-ouest. La part de chaque tranche situee sous le lit (profondeur sous la surface) prend la teneur a saturation ; le reste garde la sienne."""
    n = slices.shape[1]
    dz = (z2 + z3) / n
    i = torch.arange(n, device=slices.device, dtype=slices.dtype)
    top = torch.as_tensor(z1, dtype=slices.dtype, device=slices.device).reshape(-1, 1) + i[None, :] * dz[:, None]
    share = torch.clamp((top + dz[:, None] - bed_depth[:, None]) / torch.clamp(dz[:, None], min=1e-9), 0.0, 1.0)
    return slices * (1.0 - share) + thetas[:, None] * share


def bedrock_depth_with_floor(depth, minimum):
    """Profondeur du profil au-dessus du roc bornée par column.bedrock_depth_min_m (2026-12-01) : la carte moyennée sur un tronçon
    descend à 1 cm sur le roc affleurant, où les tranches deviennent des lamelles et le pas implicite singulier. None : inchangée."""
    if minimum is None:
        return depth
    return torch.clamp(depth, min=float(minimum))




def rock_properties_at(node_coords):
    """Conductivite (m/j) et porosite de drainage du roc de chaque troncon, lues dans groundwater.rock_table
    (colonnes lon, lat, k_rock_m_per_day, drainable_porosity ; experiments/unified-profile/build_rock_table.py)
    et appariees aux coordonnees [lon, lat] arrondies a 1e-4 degre ; un troncon absent prend la mediane de la table."""
    import numpy as np
    import pandas as pd
    path = os.path.expandvars(str(settings.get("groundwater.rock_table")).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if path not in _ROCK_CACHE:
        t = pd.read_parquet(path, columns=["lon", "lat", "k_rock_m_per_day", "drainable_porosity"])
        keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
        _ROCK_CACHE[path] = (dict(zip(keys, zip(t["k_rock_m_per_day"].tolist(), t["drainable_porosity"].tolist()))), (float(t["k_rock_m_per_day"].median()), float(t["drainable_porosity"].median())))
    table, median = _ROCK_CACHE[path]
    c = node_coords.detach().cpu().double().numpy()
    values = [table.get(k, median) for k in (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist()]
    return torch.tensor([v[0] for v in values], dtype=torch.float32), torch.tensor([v[1] for v in values], dtype=torch.float32)


@dataclass
class HydrotelColumnState:
    """État interne de la colonne (plus riche que HydroState : la neige a 3
    classes avec cold content + eau retenue + albédo, le gel a un profil de
    température, le wetland un volume). theta1/2/3 et le couvert nival agrégé
    sont exposés pour la compatibilité avec HydroState/routage."""
    theta1: Tensor
    theta2: Tensor
    theta3: Tensor
    snow: dict                 # {classe: (stock,hauteur,chaleur,eau), 'albedo_'+classe, 'couvert_nival_mm'}
    frost_profile: Tensor      # (n_nodes, n_depth) température du sol
    wet_vol: Tensor            # (n_nodes,) volume milieu humide [m3]
    # États des cascades de Nash de l'hydrogramme de VERSANT (use_hillslope_uh) :
    # surface (uh_s1,uh_s2) + interflow (uh_s3,uh_s4). None si UH désactivé.
    uh_s1: Tensor | None = None
    uh_s2: Tensor | None = None
    uh_s3: Tensor | None = None
    uh_s4: Tensor | None = None
    # Teneurs des tranches profondes (column.deep_slices), (n_nodes, N) ; None sans tranches ou avant le premier pas.
    slices: Tensor | None = None

    def detach(self) -> "HydrotelColumnState":
        sn = {}
        for k, v in self.snow.items():
            sn[k] = tuple(t.detach() for t in v) if isinstance(v, tuple) else v.detach()
        _d = lambda t: t.detach() if t is not None else None
        return HydrotelColumnState(
            self.theta1.detach(), self.theta2.detach(), self.theta3.detach(),
            sn, self.frost_profile.detach(), self.wet_vol.detach(),
            _d(self.uh_s1), _d(self.uh_s2), _d(self.uh_s3), _d(self.uh_s4), _d(self.slices))


class HydrotelColumn(nn.Module):
    """Colonne verticale fidèle Hydrotel, un pas de temps journalier, vectorisée."""

    def __init__(self, use_frost: bool = True,
                 soil_n_substep: int = 48, frost_intervalle: float = 0.05,
                 frost_temp_ini: float = 4.0, frost_threshold: float = -0.5,
                 frost_fs: float = 2.35, frost_kt: float = 0.8,
                 frost_cs: float = 1.0e6, frost_cice: float = 4.0e6,
                 t_neige_seuil: float = 0.0, compile_soil: bool = False,
                 use_hillslope_uh: bool = False,
                 melt_mode: str = "degree_day", use_aquifer: bool = False,
                 frozen_gate_continuous: bool = False, spatial_melt: bool = False,
                 canopy_melt_lag: bool = False) -> None:
        super().__init__()
        _n_sub = settings.get("column.n_substeps")
        soil_n_substep = int(_n_sub if _n_sub is not None else soil_n_substep)
        # Fonte SPATIALE : module les facteurs de fonte par classe avec le C_f du
        # NeRF (borné [0.5, 8], cible littérature 4.5 -> échelle neutre 1.0). Le
        # facteur de fonte devient un champ appris par nœud (sud-nord QC) au lieu
        # d'un scalaire global rustiné à la main (melt_factor_scale).
        self.spatial_melt = bool(spatial_melt)
        # Verrou de fonte par canopée appris plutôt qu'ancré (R56).
        self.canopy_melt_lag = bool(canopy_melt_lag)
        self.use_frost = bool(use_frost)
        self.use_hillslope_uh = bool(use_hillslope_uh)
        # Mode de fonte : "degree_day" (clone fidèle, indice radiation géométrique)
        # ou "eti" (Enhanced Temperature Index, radiation RÉELLE sw_in = canal FB).
        self.melt_mode = str(melt_mode)
        self.sw_channel = 6 if self.melt_mode == "eti" else None   # FB = canal 6 du forçage (cache -eb)
        # Aquifère restituant OPTIONNEL (meandre > Hydrotel) : route le drainage L3
        # (sinon baseflow instantané, recharge perdue cf. C++) dans un réservoir
        # linéaire qui SOUTIENT L'ÉTIAGE. Prélèvements souterrains agissent dans le
        # réservoir. k_gw par nœud (NeRF), contraint GRACE. OFF = clone Hydrotel fidèle.
        self.use_aquifer = bool(use_aquifer)
        self.aquifer = AquiferModule() if self.use_aquifer else None
        # NAPPE LIBRE (opt-in, 2026-09-19) : remplace le réservoir par une surface libre dont
        # la profondeur est l'état. Posée par le pilote via `nappe_libre = dict(...)`. Elle
        # apporte les trois mécanismes que le réservoir n'a pas : une profondeur commensurable
        # aux puits par la porosité de drainage, une loi stock-débit en carré de la charge qui
        # découple l'amplitude du retard, et une extraction depuis la zone saturée, seul
        # moyen de creuser l'étiage estival de la nappe.
        self.free_water_table = None
        self._water_table = None

        self.t_neige_seuil = t_neige_seuil   # seuil pluie/neige (split de phase, TODO: règle Hydrotel exacte)
        self.snow = DegreJourModifie(pas_de_temps=24)
        # Terme de fonte appris (snow.learned_melt, R392) ; nom en snow_learn_ pour le taux propre de l'entraîneur.
        self.snow_learn_melt = None
        if settings.get("snow.learned_melt"):
            from meandre.vertical.learned_melt import LearnedMelt
            self.snow_learn_melt = LearnedMelt()
        # Sonde de l'énergie de fonte (probe.melt_energy) : gradient de la perte par classe de mois, température et rayonnement.
        self.snow_learn_probe = None
        if settings.get("probe.melt_energy"):
            from meandre.vertical.learned_melt import MeltEnergyProbe
            self.snow_learn_probe = MeltEnergyProbe(settings.get("probe.melt_energy"), per_node_day=settings.get("probe.melt_energy_node_day"))
        # Trace du gradient le long de la colonne d'un tronçon (probe.gradient_trace, R663).
        self.gradient_trace = None
        if settings.get("probe.gradient_trace"):
            from meandre.probes.gradient_trace import GradientTrace
            self.gradient_trace = GradientTrace(settings.get("probe.gradient_trace"))
        self.frost = Rankinen(frost_intervalle, frost_temp_ini, frost_threshold, frost_fs,
                              frost_kt, frost_cs, frost_cice, pas_de_temps=24)
        # compile_soil : torch.compile du sol, le seul poste qui compte. Le temps
        # mural est dominé par le pilotage CPU de la boucle de sous-pas (banc OUTV
        # 2026-08-19 : colonne 98 % du pas, routage 1,7 %), et fondre cette boucle
        # vaut x17,6 sur avant+arrière (157,5 -> 9,0 min/époque, 3412 nœuds).
        # Boucle de sous-pas static = résultats IDENTIQUES au mode break (vérifié).
        # La compilation DÉROULE la boucle de sous-pas : au-delà de ~64 itérations le
        # graphe explose (RecursionError dans l'inductor, mesuré à 300). On désactive
        # alors la compilation plutôt que de brider la physique.
        # (Un mode compile_column, qui compilait TOUT le pas, a été retiré le
        # 2026-08-19 : sa compilation échouait et retombait en eager en silence,
        # pour un résultat 1,5x PLUS LENT que l'eager franc — il forçait le sol
        # static, donc les 64 sous-pas s'exécutaient tous sans sortie anticipée.)
        if soil_n_substep > 64 and compile_soil:
            print(f"[colonne] compilation DÉSACTIVÉE : {soil_n_substep} sous-pas "
                  f"dérouleraient un graphe trop profond (limite ~64)")
            compile_soil = False
        soil_static = bool(compile_soil)
        # Plafond de sous-pas de Courant, réglable par MEANDRE_NSUBSTEP. Le C++ boucle
        # JUSQU'À épuiser le pas de temps ; le plafond est une concession au GPU. Plus le
        # sol est PERMÉABLE, plus la condition de Courant exige de sous-pas : sur GASP
        # (ks 4.6× celui d'OUTV) le plafond mord bien plus, l'eau du temps non traité part
        # au ruissellement par la fermeture de masse, et le sol s'assèche (theta1/theta2
        # à 0.63/0.55 d'Hydrotel contre 0.96/0.95 sur OUTV).
        self.soil = BV3C2Clone(n_substep=soil_n_substep, static=soil_static,
                               frozen_gate_continuous=frozen_gate_continuous)
        # SOL A N TRANCHES (column.deep_slices, 2026-11-29) : les couches 2 et 3 deviennent un seul sol decoupe en tranches egales
        # (meandre/vertical/deep_slices.py) ; 0 garde le clone, sans rien changer.
        self.deep_slices = int(settings.get("column.deep_slices") or 0)
        self.deep_soil = None
        # Crochet du gradient propage (trainer.propagated_state_gradient, etat « slices ») : appele en fin de setup_simulate
        # avec l'etat interne, il remplace les teneurs des tranches par des feuilles ; None hors de ce reglage.
        self.slices_start_hook = None
        if self.deep_slices:
            from meandre.vertical.deep_slices import DeepSliceSoil
            self.deep_soil = DeepSliceSoil(self.deep_slices, soil_n_substep, frozen_gate_continuous=frozen_gate_continuous)
        if compile_soil:
            # FORMES DYNAMIQUES, opt-in (2026-09-15). A formes fixes, chaque domaine d'une
            # taille differente recompile de zero : mesure du jour, huit minutes et demie
            # par region, refaites quinze fois pour refaire les caches de naturalisation,
            # alors que la passe elle-meme coute cinq minutes et demie. En dynamique, la
            # taille du domaine devient un argument d'execution et une seule compilation
            # sert toutes les regions, le cache de l'inductor la reportant d'un processus
            # a l'autre. Defaut INCHANGE : le mode fixe reste celui qui a ete mesure a
            # x17,6 sur l'entrainement, et le dynamique peut couter quelques pour cent au
            # pas. Le reglage column.dynamic_compile l'active.
            _dyn = settings.get("column.dynamic_compile")
            self.soil = torch.compile(self.soil, dynamic=True if _dyn else False)
        self._static = None      # posé par set_static()
        self.z1 = float(settings.get("column.z1"))   # épaisseur de la couche 1, déclarée (column.z1) ; Z2 et Z3 viennent du champ

        # ── Paramètres globaux apprenables (absents du NeRF) ──
        import math as _m
        # Bornes de Campbell, déclarées (column.campbell_b_bounds, column.campbell_psi_s_bounds_m).
        self._b_bounds = tuple(settings.get("column.campbell_b_bounds")); self._psis_bounds = tuple(settings.get("column.campbell_psi_s_bounds_m"))
        def _inv(v, lo, hi):
            f = min(max((v - lo) / (hi - lo), 1e-4), 1 - 1e-4)
            return torch.tensor(_m.log(f / (1 - f)))
        tx = SOIL_TEXTURES[settings.get("column.campbell_initial_texture")]   # init Campbell (column.campbell_initial_texture)
        for i in (1, 2, 3):
            setattr(self, f"b{i}_raw", nn.Parameter(_inv(1.0 / tx["lam"], *self._b_bounds)))
            setattr(self, f"psis{i}_raw", nn.Parameter(_inv(tx["psis"], *self._psis_bounds)))
        self.log_etr_alpha = nn.Parameter(torch.tensor(_m.log(float(settings.get("column.etr_alpha_init")))))      # assèchement ETR (column.etr_alpha_init)
        # fonte degré-jour par classe (softplus pour positivité), init Hydrotel 12/14/16
        self.sp_fonte_conif = nn.Parameter(torch.tensor(_m.log(_m.exp(12.0) - 1)))
        self.sp_fonte_feu = nn.Parameter(torch.tensor(_m.log(_m.exp(14.0) - 1)))
        self.sp_fonte_dec = nn.Parameter(torch.tensor(_m.log(_m.exp(16.0) - 1)))
        # ETI (mode "eti") : facteurs de fonte température (tf, m/°C/j) et radiation
        # (srf, m/j par W/m²), softplus pour positivité. Init Pellicciotti 2005 (neige,
        # journalier) : TF≈1.2 mm/°C/j, SRF≈0.0094 mm/j par W/m². (Corrigé 2026-07-13 :
        # l'ancienne init srf 0.2 mm/j/(W/m²) était ~20× trop forte → fonte radiative
        # ~30 mm/j au départ, cause de l'échec du run ETI cold-start du 2026-07-08.)
        self.sp_tf = nn.Parameter(torch.tensor(_m.log(_m.exp(0.0012) - 1)))
        self.sp_srf = nn.Parameter(torch.tensor(_m.log(_m.exp(9.4e-6) - 1)))
        # Hydrogramme unitaire de VERSANT (cascade de Nash 2 réservoirs, fidèle
        # Hydrotel — porté de column.py). Lisse le ruissellement AVANT le canal,
        # par étalement des temps de parcours (préserve les pics, contrairement à
        # l'atténuation Muskingum). DEUX échelles : surface POINTUE (k court),
        # interflow LARGE (k long). À coupler avec pure_advection (canal cinématique).
        if self.use_hillslope_uh:
            self.log_uh_k_surf = nn.Parameter(torch.tensor(_m.log(0.3)))    # ~0.3 j
            self.log_uh_k_inter = nn.Parameter(torch.tensor(_m.log(2.5)))   # ~2.5 j

    def _sig(self, raw, bounds):
        return bounds[0] + (bounds[1] - bounds[0]) * torch.sigmoid(raw)

    @staticmethod
    def _spline(b, psis):
        A = (1.0 + 2.0 * b) / (2.0 + 2.0 * b)
        psi_i = psis * A.pow(-b); dpsi_i = -psis * b * A.pow(-b - 1.0); r = psi_i / dpsi_i
        nn_ = (A * A - A - 2.0 * r * A + r) / (A - 1.0 - r)
        mm_ = -dpsi_i / (2.0 * A - nn_ - 1.0)
        return A, mm_, nn_

    # ── Paramètres statiques par nœud ───────────────────────────────────
    def set_static(self, p_snow: dict, p_soil: dict, p_etr: dict,
                   wetland: dict | None = None, n_depth: int = 31,
                   frost_state: dict | None = None) -> None:
        """Pose les paramètres statiques par nœud (une fois par simulate).
        p_snow : params DegreJourModifie (lat, ce1, ce0, pct_*, coeff_fonte_*, ...).
        p_soil : params BV3C2 (make_params : Campbell + fsa/fse/fsi + krec/cin/slope + z).
        p_etr  : params ETR (thetacc, thetapf, alpha, des, coef_assech, z11/z22/z33,
                 classes : liste de (pct, jours_bp, leaf_bp, root_bp)).
        wetland: params milieu humide par nœud (A,B,wetnvol,wetmxvol,wet_k,c_ev,
                 c_prod,hru_ha,wet_fr) ou None si aucun.
        n_depth: nombre de nœuds du profil de gel."""
        # gel : proprietes thermiques par noeud (kt_sol, c_sol, fs_neige) quand le
        # champ les produit. Absentes d'un ancien point de reprise, Rankinen retombe
        # sur ses scalaires C++ et le clone reste fidele.
        self._static = dict(snow=p_snow, soil=p_soil, etr=p_etr, wetland=wetland,
                            n_depth=n_depth, frost_state=frost_state or {})
        # Les breakpoints de phénologie sont convertis en tenseurs ICI, une fois par
        # simulate, et NON dans forward. La conversion (torch.as_tensor sur une liste
        # de tenseurs 0-d) est de la préparation de données : dans le pas, elle rendait
        # la colonne incompilable (dynamo échoue à tracer as_tensor sur des faux
        # tenseurs, mesuré le 2026-08-19) alors que la colonne est ~80 % du temps.
        _ref = p_soil.get("ks1")
        if _ref is None or (torch.is_tensor(_ref) and _ref.dim() == 0):
            # ignorer les scalaires 0-d (ex. un krec pose en tenseur scalaire par les
            # bancs) : la cle de cache a besoin de n_nodes, donc d'un tenseur 1-d.
            _ref = next((v for v in p_soil.values()
                         if torch.is_tensor(v) and v.dim() >= 1), None)
        self._pheno_cache = None
        self._pheno_cache_key = None
        if _ref is not None and p_etr.get("classes"):
            self._pheno_tensors(p_etr["classes"], _ref)

    # ── Seam NeRF/territorial → params (Phase A) ────────────────────────
    def params_from_nerf(self, sp, territorial, node_coords):
        """Assemble les params statiques par nœud depuis le NeRF (SpatialParams)
        et le territorial. Sol : thetas/ks/fc/wp/Z du NeRF, Campbell b/psis/krec
        globaux apprenables. Split fsa/fse/fsi FIDÈLE depuis l'occupation brute.
        Classes neige/ETR depuis l'occupation disponible (forêt agrégée si le
        split conif/feuillus brut manque — voir _raw_keep / rebuild).
        Pose le résultat via set_static() et retourne (p_snow, p_soil, p_etr)."""
        like = sp.porosity_1
        # OCCUPATION DU SOL : les fractions posées par set_land_cover() (PHYSITEL brut)
        # priment sur le territorial, dont les colonnes `f_*` de la base du Québec sont
        # CENTRÉES-RÉDUITES et dont les `f_*_raw` n'existent pas — voir
        # meandre.adapters.physitel.hydrotel_calib.load_occupation_sol.
        _lc = getattr(self, "_land_cover", None)
        _gp0 = territorial.get_physical
        gp = (lambda k: (_lc[k] if (_lc is not None and k in _lc) else _gp0(k)))
        z = lambda k, d: (gp(k) if gp(k) is not None else torch.full_like(like, d))

        # occupation brute
        f_water = z("f_water_raw", 0.0); f_lake = z("lake_fraction_raw", 0.0)
        f_urban = z("f_urban_raw", 0.0); f_forest = z("f_forest_raw", 0.0)
        f_wet = z("f_wetland_raw", 0.0)
        # FRACTION D'EAU LIBRE (column.open_water_fraction, audit du 2026-12-01) : lake_fraction_raw vaut la fraction d'eau de tout troncon
        # qui n'est pas un lac et n'existe que dans la base de l'Outaouais moyen ; ajoutee a f_water_raw, elle double l'eau libre de ce
        # territoire simule seul, et disparait du domaine provincial (intersection des attributs). « land_cover » ne lit que f_water_raw.
        _owf = settings.get("column.open_water_fraction")
        if _owf == "land_cover":
            fse = torch.clamp(f_water, 0.0, 1.0)
        elif _owf == "water_and_lake":
            fse = torch.clamp(f_water + f_lake, 0.0, 1.0)
        else:
            raise ValueError(f"column.open_water_fraction inconnu : {_owf!r} (water_and_lake ou land_cover)")
        fsi = torch.clamp(f_urban, 0.0, 1.0)
        fsa = torch.clamp(1.0 - fse - fsi, 0.0, 1.0)
        # GARDE-FOU D'ENTRÉES (dette #3 du registre). `get_physical` renvoie None quand
        # la colonne demandée n'existe pas, et le code prend alors un DÉFAUT sans le
        # moindre message : c'est ainsi que méandre a simulé le Québec avec 0 % de forêt
        # et 0 % d'eau libre pendant des mois. On imprime UNE FOIS ce que la physique
        # reçoit réellement, et on avertit si l'occupation est manifestement absente.
        if not getattr(self, "_inputs_checked", False):
            self._inputs_checked = True
            _ff, _fw = float(f_forest.mean()), float(f_water.mean())
            _fu, _fwe = float(f_urban.mean()), float(f_wet.mean())
            print(f"[colonne] occupation reçue : forêt {_ff:.3f} | eau {_fw:.3f} | "
                  f"imperméable {_fu:.3f} | humide {_fwe:.3f} | fsa {float(fsa.mean()):.3f}")
            if _ff + _fw + _fu + _fwe < 1e-6:
                print("[colonne] AVERTISSEMENT : occupation du sol TOUTE NULLE. Le "
                      "territoire sera traité comme du sol nu découvert (classe de neige "
                      "la plus fondante, aucun ruissellement sur l'eau libre). Vérifier "
                      "que les colonnes `f_*_raw` existent, ou poser set_land_cover().")
        # pente = géométrie universelle. Priorité : slope_fraction (présent dans le
        # cache PHYSITEL, déjà en fraction), sinon mean_slope_pct_raw/100, sinon défaut.
        slope_frac = gp("slope_fraction")
        _slo, _shi = settings.get("column.slope_bounds")
        if slope_frac is not None:
            slope = torch.clamp(slope_frac.to(like.dtype), _slo, _shi)
        else:
            slope = torch.clamp(z("mean_slope_pct_raw", float(settings.get("column.slope_default_pct"))) / 100.0, _slo, _shi)

        # orientation depuis l'aspect (sin/cos dans .data) → code 0-7
        try:
            si = territorial.data[:, territorial.columns.index("sin_aspect")]
            co = territorial.data[:, territorial.columns.index("cos_aspect")]
            asp = (torch.rad2deg(torch.atan2(si, co)) % 360.0)
            orient = torch.round(asp / 45.0) % 8
        except (ValueError, AttributeError):
            orient = torch.full_like(like, float(settings.get("column.aspect_default_code")))
        lat = node_coords[:, 1].to(like.dtype)
        ce1, ce0 = init_ce(lat, slope, orient)

        # classes neige : forêt → feuillus (split conif brut indispo sur OD), reste découvert
        f_conif_raw = gp("f_forest_conifer_raw")
        if f_conif_raw is not None:        # disponible après rebuild → split fidèle
            pct_conifer = f_conif_raw
            _mix = gp("f_forest_mixed_raw")
            pct_deciduous = gp("f_forest_deciduous_raw") + (_mix if _mix is not None else 0.0)
        else:                               # fallback OD : toute la forêt en feuillus
            pct_conifer = torch.zeros_like(like); pct_deciduous = f_forest
        sp_ = torch.nn.functional.softplus
        # échelle de fonte par nœud (C_f / snow.melt_scale_reference, bornée par snow.melt_scale_bounds), sinon 1.0 partout
        if self.spatial_melt and hasattr(sp, "C_f"):
            _mlo, _mhi = settings.get("snow.melt_scale_bounds")
            mscale = torch.clamp(sp.C_f / float(settings.get("snow.melt_scale_reference")), _mlo, _mhi)
        else:
            mscale = torch.ones_like(like)
        if getattr(self, "_melt_anchored", False):
            # ancrage RÉGIONAL (degre_jour_modifie.csv) : taux et seuils calés par
            # nœud ; spatial_melt (mscale) module multiplicativement autour.
            cf_c = self.melt_taux_c / 1000.0 * mscale
            cf_f = self.melt_taux_f / 1000.0 * mscale
            cf_d = self.melt_taux_d / 1000.0 * mscale
            se_c, se_f, se_d = self.melt_seuil_c, self.melt_seuil_f, self.melt_seuil_d
            tgeo, dmax, tass = self.melt_taux_geo, self.melt_dens_max, self.melt_tasse
            # SEUIL DE FONTE APPRIS PAR CLASSE (R56, opt-in). Les TAUX restent ancrés ;
            # seul le verrou -- la constante qui décide QUAND la fonte est permise --
            # redevient un champ. C'est la loi des ancrages appliquée à la lettre :
            # on garde du calage ce qui est une propriété de la surface, on rend au
            # NeRF ce qui était une compensation calée contre l'hydrogramme. La
            # structure (offsets positifs empilés) garantit conifère >= feuillu >=
            # découvert, donc les trois seuils ne peuvent pas se compenser entre eux.
            if self.canopy_melt_lag and hasattr(sp, "dT_canopee_feu"):
                se_d = sp.T_melt
                se_f = se_d + sp.dT_canopee_feu
                se_c = se_f + sp.dT_canopee_conif
        else:
            cf_c = sp_(self.sp_fonte_conif) / 1000.0 * mscale
            cf_f = sp_(self.sp_fonte_feu) / 1000.0 * mscale
            cf_d = sp_(self.sp_fonte_dec) / 1000.0 * mscale
            # SEUIL de fonte = champ T_melt du NeRF (par nœud, appris des attributs).
            # Était codé en dur à 0°C et T_melt était MORT (audit 2026-07-25) : LE
            # levier de timing du freshet (les seuils calés valent +0.15 KGE sur GASP).
            # Init/prior T_melt = -0.5°C (littérature), supervisable par w_snow MOD10.
            if self.spatial_melt and hasattr(sp, "T_melt"):
                se_c = se_f = se_d = sp.T_melt
            else:
                se_c = se_f = se_d = torch.zeros_like(like)
            tgeo = torch.full_like(like, float(settings.get("snow.ground_melt_mm_per_day"))); dmax = torch.full_like(like, 466.0)
            tass = torch.full_like(like, 0.1)
        # FONTE PAR LA CHALEUR DU SOL (2026-10-09, opt-in) : le calage d'Hydrotel pose 0,5 mm/j
        # constants tout l'hiver (snow.ground_melt_mm_per_day hors calage regional) ; SNOW-17 (Anderson 2006)
        # place la fonte journaliere au sol entre 0 et 0,3 mm/j. Attribut absent = reglage declare.
        _gm = getattr(self, "ground_melt_mm_per_day", None)
        if _gm is not None:
            tgeo = torch.full_like(like, float(_gm))
        p_snow = dict(lat=lat, ce1=ce1, ce0=ce0,
                      pct_conifers=pct_conifer, pct_feuillus=pct_deciduous,
                      pct_autres=torch.clamp(1.0 - pct_conifer - pct_deciduous, 0.0, 1.0),
                      coeff_fonte_conifers=cf_c,
                      coeff_fonte_feuillus=cf_f,
                      coeff_fonte_decouver=cf_d,
                      seuil_fonte_conifers=se_c, seuil_fonte_feuillus=se_f,
                      seuil_fonte_decouver=se_d,
                      taux_fonte_geo=tgeo, densite_max=dmax,
                      constante_tassement=tass,
                      melt_mode=self.melt_mode,
                      tf=sp_(self.sp_tf) * torch.ones_like(like),
                      srf=sp_(self.sp_srf) * torch.ones_like(like))
        # Modulation saisonniere du facteur de fonte (R32, opt-in) : posee par le
        # pilote via `melt_seasonal_amp` (float). None = clone fidele a l'identique.
        _msa = getattr(self, "melt_seasonal_amp", None)
        if _msa is not None:
            p_snow["melt_seasonal_amp"] = float(_msa)
        # Degre-jour integrant le cycle diurne (opt-in) : pose par le pilote via
        # `melt_diurnal`. False = clone fidele a l'identique.
        if getattr(self, "melt_diurnal", False):
            p_snow["melt_diurnal"] = True

        # sol BV3C2 : NeRF (thetas/ks) + Campbell global
        b1 = self._sig(self.b1_raw, self._b_bounds); b2 = self._sig(self.b2_raw, self._b_bounds); b3 = self._sig(self.b3_raw, self._b_bounds)
        ps1 = self._sig(self.psis1_raw, self._psis_bounds); ps2 = self._sig(self.psis2_raw, self._psis_bounds); ps3 = self._sig(self.psis3_raw, self._psis_bounds)
        o1, m1, n1 = self._spline(b1, ps1); o2, m2, n2 = self._spline(b2, ps2); o3, m3, n3 = self._spline(b3, ps3)
        ob = lambda v: v * torch.ones_like(like)
        hillslope_length = gp("hillslope_length_m")
        if hillslope_length is None:
            # Les caches plus anciens portent deja longueur de troncon et aire locale.
            # Le calcul ici les rend utilisables sans reconstruire chaque territoire.
            reach_length = gp("reach_length_m")
            local_area = gp("area_km2_local")
            if reach_length is not None and local_area is not None:
                hillslope_length = local_area * 1e6 / (2.0 * torch.clamp(reach_length, min=1.0))
        z1_node = getattr(sp, "Z1", None)
        if settings.get("column.bedrock_depth_table"):
            # PROFIL JUSQU'AU ROC (2026-11-27) : la couche 3 porte la zone saturee jusqu'a la base de l'aquifere ; la nappe est la
            # surface de pression nulle de son equilibre hydrostatique, et son ecoulement lateral de Dupuit le debit de base.
            import copy as _copy
            _z1 = torch.full_like(like, self.z1) if z1_node is None else z1_node
            _depth = bedrock_depth_at(node_coords).to(device=like.device, dtype=like.dtype)
            if getattr(sp, "bedrock_depth_factor", None) is not None:
                # Profondeur de la carte corrigee par le facteur appris par troncon, borne de 0,25 a 4 et rappele vers 1 en moyenne.
                _depth = _depth * sp.bedrock_depth_factor
            _depth = bedrock_depth_with_floor(_depth, settings.get("column.bedrock_depth_min_m"))
            _z1, _z2, _z3 = layers_to_bedrock(_z1, sp.Z2, sp.Z3, _depth)
            sp = _copy.copy(sp)
            sp.Z1, sp.Z2, sp.Z3 = _z1, _z2, _z3
            z1_node = _z1
        p_soil = dict(z1=torch.full_like(like, self.z1) if z1_node is None else z1_node, z2=sp.Z2, z3=sp.Z3,
                      thetas1=sp.porosity_1, thetas2=sp.porosity_2, thetas3=sp.porosity_3,
                      ks1=sp.K_sat_1 / 24.0, ks2=sp.K_sat_2 / 24.0, ks3=sp.K_sat_3 / 24.0,
                      b1=ob(b1), b2=ob(b2), b3=ob(b3), psis1=ob(ps1), psis2=ob(ps2), psis3=ob(ps3),
                      omegpi1=ob(o1), omegpi2=ob(o2), omegpi3=ob(o3), mm1=ob(m1), mm2=ob(m2), mm3=ob(m3),
                      nn1=ob(n1), nn2=ob(n2), nn3=ob(n3),
                      # RECHARGE : CHAMP par noeud, sortie du NeRF depuis le
                      # 2026-08-20. C'etait un scalaire global -- une seule valeur pour
                      # toute une region -- ce qui interdisait de suivre la geologie, de
                      # repondre a l'urbanisation d'un territoire agricole, ou d'etre
                      # confronte a une carte regionale allant de 0 a 400 mm/an. Le
                      # scalaire krec_raw est RETIRE : le laisser en repli en aurait
                      # fait une quatorzieme sortie morte (dette #5 du registre).
                      krec=sp.krec,
                      slope=slope, hillslope_length_m=hillslope_length,
                      canopy_forest_fraction=torch.clamp(f_forest, 0.0, 1.0),
                      canopy_agriculture_fraction=torch.clamp(z("f_agriculture_raw", 0.0), 0.0, 1.0),
                      cin=torch.full_like(like, float(settings.get("column.courant_variation"))),
                      fsa=fsa, fse=fse, fsi=fsi, coef_recharge=torch.zeros_like(like))
        # LIT DE LA RIVIERE (column.river_bed_depth, 2026-12-01) : profondeur du lit sous la surface par troncon, geometrie hydraulique a
        # pleins bords sur l'aire drainee ; lue par l'ecoulement lateral de Dupuit des couches et des tranches. Absente sous « none ».
        from meandre.vertical.soil_processes import river_bed_depth as _river_bed_depth
        # Sous « hand_plus_channel » (audit du 2026-12-01, defaut 3) la profondeur est comptee depuis la surface MOYENNE du versant :
        # hauteur moyenne au-dessus du drainage du troncon (column.river_bed_hand_table) plus la profondeur a pleins bords.
        _bed_mode = settings.get("column.river_bed_depth")
        _hand = river_bed_hand_at(node_coords) if _bed_mode == "hand_plus_channel" else None
        _bed = _river_bed_depth(gp("area_km2_physical") if _bed_mode != "none" else None, hand_m=_hand)
        if settings.get("column.river_bed_learned"):
            if _bed is None:
                raise ValueError("column.river_bed_learned demande column.river_bed_depth")
            _bed = _bed * sp.river_bed_factor.to(_bed)
        # Facteur par troncon sur la profondeur du lit, pose par une campagne de parametres (meandre/run/parameter_copies.py) ; absent en usage normal.
        _bed_factor = getattr(self, "river_bed_factor", None)
        if _bed is not None and _bed_factor is not None:
            _bed = _bed * _bed_factor.to(_bed)
        if _bed is not None:
            _bed = _bed.to(device=like.device, dtype=like.dtype)
            p_soil["river_bed_depth_m"] = _bed
            if not getattr(self, "_river_bed_reported", False):
                _q = torch.quantile(_bed.detach().double().cpu(), torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
                _base = (p_soil["z1"] + sp.Z2 + sp.Z3).detach().to(_bed)
                _below = float((_bed >= _base).double().mean())
                print(f"[lit] profondeur du lit sous la surface ({_bed_mode}), {_bed.numel()} troncons : 10e centile {_q[0]:.2f} m, mediane {_q[1]:.2f} m, 90e centile {_q[2]:.2f} m ; lit au niveau du roc ou dessous (base du profil) sur {100.0 * _below:.1f} % des troncons")
                self._river_bed_reported = True
        # Exposant de l'aire contributive par troncon (column.saturated_area_exponent_from_field, R672) ; lu par bv3c2 seulement si le reglage est pose.
        if getattr(sp, "vsa_exponent", None) is not None:
            p_soil["vsa_exponent"] = sp.vsa_exponent
        # MUALEM-VAN GENUCHTEN (column.retention = "van_genuchten", 2026-11-03) : n est la sortie
        # vg_n du champ ; theta_r et alpha font passer la courbe par la capacite au champ et le
        # point de fletrissement de chaque couche. Sans le reglage, Campbell (clone fidele).
        # COURBE PARAMETREE DIRECTEMENT (column.vg_direct, 2026-11-30, decision d'Essi) : alpha et n appris par troncon pour la couche 1
        # (vg_alpha_1, vg_n_1) et pour le sol profond, couches 2 et 3 et tranches (vg_alpha_deep, vg_n_deep) ; theta_s est la porosite de
        # la couche, theta_r celui de la classe de texture du troncon (vg_residual, pose par le pilote, non appris). Ni capacite au champ ni
        # point de fletrissement : fc2, wp2, wp3 valent None et toute lecture restante echoue au lieu d'agir en silence.
        vg_direct = bool(settings.get("column.vg_direct"))
        if vg_direct:
            if settings.get("column.retention") != "van_genuchten":
                raise ValueError("column.vg_direct demande column.retention = 'van_genuchten'")
            if settings.get("column.water_stress") != "matric":
                raise ValueError("column.vg_direct demande column.water_stress = 'matric' : le stress sur l'eau utile lit la capacite au champ et le point de fletrissement")
            if getattr(self, "deep_retention", None) is not None:
                raise ValueError("column.vg_direct et column.deep_retention_pedotransfer s'excluent : la pedotransfert donne une capacite au champ et un point de fletrissement")
            _residual = getattr(self, "vg_residual", None)
            if _residual is None:
                raise ValueError("column.vg_direct demande la teneur residuelle par troncon (set_vg_residual, tiree de column.vg_texture_table)")
            _thr1 = _residual["1"].to(like)
            _thrd = _residual["deep"].to(like)
            for _i, (_ths, _thr, _alpha, _n) in enumerate(((sp.porosity_1, _thr1, sp.vg_alpha_1, sp.vg_n_1), (sp.porosity_2, _thrd, sp.vg_alpha_deep, sp.vg_n_deep), (sp.porosity_3, _thrd, sp.vg_alpha_deep, sp.vg_n_deep)), start=1):
                if not bool((_thr < _ths).all()):
                    raise ValueError(f"column.vg_direct : teneur residuelle de la couche {_i} au-dessus de la porosite apprise sur certains troncons")
                p_soil[f"vg_n{_i}"], p_soil[f"theta_r{_i}"], p_soil[f"vg_alpha{_i}"] = _n, _thr, _alpha
            fc2 = wp2 = wp3 = None
        else:
            fc2, wp2, wp3 = sp.theta_fc_2, sp.theta_wp_2, sp.theta_wp_3
        deep = getattr(self, "deep_retention", None)
        if deep is not None:
            fc2 = torch.minimum(deep[2]["theta_fc"].to(like), sp.porosity_2 - 1e-4)
            wp2 = torch.minimum(deep[2]["theta_wp"].to(like), fc2 - 1e-4)
            wp3 = torch.minimum(deep[3]["theta_wp"].to(like), sp.theta_fc_3 - 1e-4)
        if settings.get("column.retention") == "van_genuchten" and not vg_direct:
            from meandre.hydrotel.bv3c2 import vg_through
            for _i, (_ths, _fc, _wp) in enumerate(((sp.porosity_1, sp.theta_fc_1, sp.theta_wp_1), (sp.porosity_2, fc2, wp2), (sp.porosity_3, sp.theta_fc_3, wp3)), start=1):
                _thr, _alpha = vg_through(_ths, _fc, _wp, sp.vg_n)
                p_soil[f"vg_n{_i}"], p_soil[f"theta_r{_i}"], p_soil[f"vg_alpha{_i}"] = sp.vg_n, _thr, _alpha
        # TRANSMISSIVITE D'EQUILIBRE HYDROSTATIQUE (column.lateral_transmissivity = hydrostatic, 2026-11-25) : tables par couche,
        # calculees une fois par simulation sur les parametres du champ, lues a chaque sous-pas par BASE_DUPUIT.
        if settings.get("column.lateral_transmissivity") == "hydrostatic":
            if settings.get("column.retention") != "van_genuchten":
                raise ValueError("column.lateral_transmissivity = 'hydrostatic' demande column.retention = 'van_genuchten'")
            from meandre.vertical.hydrostatic import table as _hydrostatic_table
            # CONDUCTIVITE DECROISSANTE AVEC LA PROFONDEUR (column.conductivity_decay, 2026-11-28) : couche 3 seulement, longueur apprise par troncon.
            _decay3 = sp.conductivity_decay_length if settings.get("column.conductivity_decay") else None
            for _i, (_z, _ths, _ks, _decay) in ((2, (sp.Z2, sp.porosity_2, sp.K_sat_2 / 24.0, None)), (3, (sp.Z3, sp.porosity_3, sp.K_sat_3 / 24.0, _decay3))):
                # Hauteur du lit au-dessus de la base de la couche, z_base - d (column.river_bed_depth) ; None sans lit.
                _base = p_soil["z1"] + sp.Z2 + (sp.Z3 if _i == 3 else 0.0)
                _bed_h = None if _bed is None else _base - _bed
                p_soil[f"hydrostatic{_i}"] = _hydrostatic_table(_z, _ths, p_soil[f"theta_r{_i}"], p_soil[f"vg_alpha{_i}"], p_soil[f"vg_n{_i}"], _ks, decay_length=_decay, bed_height=_bed_h) + (_ks,)
        elif settings.get("column.conductivity_decay") and int(settings.get("column.deep_slices") or 0) > 0:
            p_soil["conductivity_decay_length_m"] = sp.conductivity_decay_length
        elif settings.get("column.conductivity_decay"):
            raise ValueError("column.conductivity_decay demande column.lateral_transmissivity = 'hydrostatic' ou column.deep_slices")
        elif settings.get("column.lateral_transmissivity") != "field_capacity":
            raise ValueError(f"column.lateral_transmissivity inconnu : {settings.get('column.lateral_transmissivity')}")
        # PROFIL DE SOL DECLARE (2026-09-20). Quand une section `[soil]` a ete lue, elle
        # REMPLACE les branches historiques ci-dessous : la declaration est complete. Les
        # capacites au champ des couches 2 et 3 vivent dans le champ spatial et non dans le
        # dictionnaire de Campbell, qui ne porte que la retention ; on les y ajoute pour que
        # les formes a seuil puissent s'en servir.
        _profile = getattr(self, "soil_profile", None)
        if _profile is not None:
            # Les valeurs symboliques de la declaration, par exemple un plafond nomme
            # `k_sub`, sont remplacees ici par la sortie du champ spatial, qui donne une
            # valeur PAR TRONCON. C'est ce qui rend le plafond de percolation spatial sans
            # que la declaration ait a connaitre le champ.
            _field = {"k_sub": getattr(sp, "k_sub", None), "krec": sp.krec,
                      "k_gw": getattr(sp, "k_gw", None), "k_vert_3": getattr(sp, "k_vert_3", None),
                      "k_lat_3": getattr(sp, "k_lat_3", None), "c_conn_3": getattr(sp, "c_conn_3", None),
                      "hillslope_factor": getattr(sp, "hillslope_factor", None)}
            if getattr(self, "_rock_k", None) is not None:
                _field["k_rock"] = self._rock_k / 24.0   # m/j vers m/h, unite interne du sol
            _field = {k: v for k, v in _field.items() if v is not None}
            for _field_name in getattr(self, "_soil_learn_names", ()):
                _field[_field_name] = torch.exp(getattr(self, _field_name))
            p_soil["soil_profile"] = _profile.resolved(_field)
            if any(proc.form == "BASE_DUPUIT" for proc in _profile.processes) and settings.get("groundwater.hillslope_length_table") and node_coords is not None:
                # La loi de Dupuit lit la longueur de versant du reseau hydrographique detaille (GRHQ), celle de
                # la nappe, et non celle du reseau de PHYSITEL, cinq fois plus longue.
                hillslope_length = hillslope_length_at(node_coords).to(like.device, like.dtype)
                p_soil["hillslope_length_m"] = hillslope_length
            if any(proc.form in ("BASE_HILLSLOPE_SATURATED", "BASE_DUPUIT") for proc in _profile.processes):
                if hillslope_length is None or not torch.all(torch.isfinite(hillslope_length) & (hillslope_length > 0)):
                    raise ValueError("la longueur de versant doit etre finie et strictement positive")
                # La géométrie est fixe pendant la simulation. La vérifier ici évite
                # une synchronisation du GPU à chaque sous-pas du sol.
                p_soil["hillslope_length_checked"] = True
            # Part agricole brute du troncon, lue par le drainage agricole declare (2026-10-04).
            _lca = getattr(self, "_land_cover", None) or {}
            if "f_agriculture_raw" in _lca:
                p_soil["agri_frac"] = torch.as_tensor(_lca["f_agriculture_raw"]).to(like)
            if not vg_direct:
                p_soil["thetacc2"] = fc2
                p_soil["thetacc3"] = sp.theta_fc_3
                # Points de fletrissement des couches 2 et 3, lus par la vidange lente au-dessus
                # du point de fletrissement (2026-10-02) ; sorties du champ jusque-la mortes.
                p_soil["thetapf1"] = sp.theta_wp_1
                p_soil["thetapf2"] = wp2
                p_soil["thetapf3"] = wp3
        # COUPLAGE NAPPE-COLONNE (opt-in, 2026-09-19). La percolation au bas du profil
        # suppose un gradient unitaire, ce qui n'a de sens que si la surface libre est
        # NETTEMENT plus bas. Quand la nappe remonte jusqu'a la base du sol, le gradient
        # disparait et le drainage cesse. Sans ce terme, la couche 3 se draine dans un vide
        # et reste saturee a 0,50 quelle que soit la loi essayee, si bien qu'elle n'a jamais
        # de place pour absorber la fonte. Le facteur est calcule sur l'etat de la VEILLE,
        # ce qui evite un point fixe dans le pas de temps ; le decalage d'un jour est
        # negligeable devant le temps de reponse de la nappe.
        _grad = getattr(self, "_l3_gradient", None)
        if _grad is not None:
            p_soil["l3_gradient"] = _grad
        # Porte de gel du drainage profond, posee par le pilote. 0.5 == fidele Hydrotel.
        _l3g = getattr(self, "l3_gel_facteur", None)
        if _l3g is not None:
            p_soil["l3_gel_facteur"] = float(_l3g)

        # ETR : thetacc/thetapf du NeRF (couche 1), alpha global ; classes dispo
        alpha = torch.exp(self.log_etr_alpha)
        # PHÉNOLOGIE : profils du PROJET Hydrotel (physio/ind_fol.def et pro_rac.def)
        # s'ils ont été posés par set_phenology(), sinon les tables codées en dur.
        # Écarts mesurés sur OUTV : racines des conifères 1.531 m contre 1.0 chez nous,
        # milieux humides 1.531 contre 0.75, agriculture 0.108 contre 0.8 ; feuillus à
        # indice foliaire nul en hiver contre un plancher à 3.
        _ph = getattr(self, "_pheno", None)
        def _prof(cl):
            if _ph is not None and cl in _ph:
                return _ph[cl]
            return _JBP, _LEAF[cl], _ROOT[cl]
        et_classes = []
        # Noms des classes, dans le meme ordre : la phenologie pilotee par la meteo ne
        # s'applique qu'aux classes qui perdent leurs feuilles (MEANDRE_PHENOLOGIE_CLASSES).
        self._pheno_names = []
        def _add(pct, field_name):
            et_classes.append((pct, *_prof(field_name)))
            self._pheno_names.append(field_name)
        if pct_deciduous.sum() > 0:
            _add(pct_deciduous, "feuillus")
        if pct_conifer.sum() > 0:
            _add(pct_conifer, "conifers")
        if f_wet.sum() > 0:
            _add(f_wet, "humides")
        # DÉFICIT D'ETR D'ÉTÉ (corrigé le 2026-08-10) : seules forêt et milieu humide
        # recevaient une classe de végétation, soit 79.6 % du territoire sur OUTV.
        # L'agriculture (12 %) et le sol nu ne transpiraient PAS DU TOUT, alors que les
        # profils existent dans _LEAF/_ROOT. Il en résultait ~12 % de production
        # excédentaire, concentrée en juillet-octobre (rapports 1.48 à 1.59 contre
        # Hydrotel). On ajoute l'agriculture puis on verse le RÉSIDU de la fraction
        # perméable en classe ouverte, pour que l'ETR couvre bien tout fsa.
        pct_agri = z("f_agriculture_raw", 0.0)
        if pct_agri.sum() > 0:
            _add(pct_agri, "agri")
        if et_classes:
            _cover = pct_deciduous + pct_conifer + f_wet + pct_agri
            _rest = torch.clamp(fsa - _cover, min=0.0)
            if _rest.sum() > 0:
                _add(_rest, "ouverts")
        # DÉGRADATION GRACIEUSE : sans descriptif d'occupation (ex réseau PHYSITEL,
        # qui ne porte pas les fractions par classe), l'ET ne doit PAS tomber à 0.
        # Classe végétation par défaut sur la fraction perméable (LAI/racines
        # génériques boréal QC). La variation spatiale de l'ET vient alors du NeRF
        # (thetacc/thetapf/ks → stress + eau dispo) + alpha apprenable. Occupation
        # = optionnelle, pas un prérequis (objectif découplage).
        if not et_classes:
            et_classes.append((fsa, _JBP, _LEAF["default"], _ROOT["default"]))
            self._pheno_names.append("default")
        # z des couches, du NeRF.
        #
        # GRADIENT (2026-09-03). `float(sp.Z2.mean())` faisait DEUX choses à la fois :
        # il fournissait un scalaire au maillage de gel, qui en exige un pour compter ses
        # intervalles, et il alimentait la voie racinaire de l'évapotranspiration. Sur
        # cette seconde voie la conversion en flottant coupe le graphe : Z2 et Z3 n'y
        # recevaient aucun gradient, et toute leur variation spatiale était écrasée par
        # une moyenne. Asymétrie silencieuse, le sol les lisant par ailleurs comme des
        # tenseurs. `calcule_etr` accepte déjà l'un ou l'autre (il convertit les scalaires
        # en tenseurs), donc les deux usages se séparent sans risque.
        # .detach() explicite : ces deux scalaires ne servent QU'A dimensionner le
        # maillage de gel. Sans lui, torch emet un avertissement de conversion qui
        # finirait par masquer une vraie fuite de gradient.
        z22_s = float(sp.Z2.detach().mean())
        z33_s = float(sp.Z3.detach().mean())
        z11 = self.z1
        if getattr(sp, "Z1", None) is not None:
            z11 = sp.Z1
        z11_s = float(z11.detach().mean()) if torch.is_tensor(z11) else float(z11)
        z22, z33 = sp.Z2, sp.Z3
        # K_c (coefficient cultural) par nœud, prédit par le NeRF (borné [0.3,1.5],
        # prior vers 0.85). Multiplie l'ETP → corrige la sur-évaporation McGuinness
        # et laisse le NeRF caler le volume (β) par nœud. Levier de découplage.
        kc = sp.K_c if hasattr(sp, "K_c") else torch.ones_like(like)
        # K_c reste un coefficient de vegetation : ses bornes peuvent suivre le couvert
        # reel du troncon. Une mosaïque reçoit la moyenne ponderee de ses plages ; les
        # eaux libres lisent deja leur propre demande de reference.
        if settings.get("column.kc_bounds_by_cover"):
            agri = z("f_agriculture_raw", 0.0)
            forest = torch.clamp(f_forest, 0.0, 1.0)
            agri = torch.minimum(torch.clamp(agri, min=0.0), 1.0 - forest)
            other = 1.0 - forest - agri
            flo, fhi = settings.get("column.kc_forest_bounds")
            alo, ahi = settings.get("column.kc_agriculture_bounds")
            olo, ohi = settings.get("column.kc_other_bounds")
            lo = forest * float(flo) + agri * float(alo) + other * float(olo)
            hi = forest * float(fhi) + agri * float(ahi) + other * float(ohi)
            kc = torch.clamp(kc, min=lo, max=hi)
        p_etr = dict(thetacc=None if vg_direct else sp.theta_fc_1, thetapf=None if vg_direct else sp.theta_wp_1, alpha=alpha * torch.ones_like(like),
                     des=torch.full_like(like, float(settings.get("column.etr_des"))), coef_assech=torch.full_like(like, float(settings.get("column.etr_drying_coefficient"))),
                     z11=z11, z22=z22, z33=z33, classes=et_classes, K_c=kc, class_names=list(self._pheno_names))
        if settings.get("column.root_zone_stress") == "layered" and not vg_direct:
            p_etr["layered"] = ((fc2, wp2), (sp.theta_fc_3, wp3))
        # STRESS EN POTENTIEL MATRICIEL (column.water_stress = matric, 2026-11-26) : succion de chaque couche par sa courbe de van Genuchten, loi en S de van Genuchten (1987), compensation de Jarvis (1989).
        _water_stress = settings.get("column.water_stress")
        if _water_stress == "matric":
            if settings.get("column.retention") != "van_genuchten":
                raise ValueError("column.water_stress = 'matric' demande column.retention = 'van_genuchten'")
            _wc = float(settings.get("column.water_stress_compensation"))
            if not 0.0 < _wc <= 1.0:
                raise ValueError(f"column.water_stress_compensation doit etre dans ]0, 1] : {_wc}")
            # Sous column.slices_single_porosity, la couche 2 fictive des tranches prend leur courbe, celle de la couche 3 : porosite,
            # teneur residuelle, alpha et n (audit du 2026-12-01).
            _l2 = 3 if (self.deep_slices and settings.get("column.slices_single_porosity")) else 2
            _ths2 = sp.porosity_3 if _l2 == 3 else sp.porosity_2
            p_etr["matric"] = {"layers": tuple((_ths, p_soil[f"vg_n{_j}"], p_soil[f"theta_r{_j}"], p_soil[f"vg_alpha{_j}"]) for _ths, _j in ((sp.porosity_1, 1), (_ths2, _l2), (sp.porosity_3, 3))),
                               "psi50": float(settings.get("column.water_stress_psi50_m")), "shape": float(settings.get("column.water_stress_shape")), "compensation": _wc}
        elif _water_stress != "available_water":
            raise ValueError(f"column.water_stress inconnu : {_water_stress}")

        # milieu humide isolé : actif SI le territorial porte la géométrie par nœud
        # (wet_a_raw). Sinon None (colonne sol seul, ex SLSO). Masqué + sûr gradient.
        wetland = self._wetland_from_territorial(territorial, like)

        # Le maillage de gel compte des intervalles : il lui faut un SCALAIRE.
        n_depth = n_intervalles(z11_s + z22_s + z33_s, self.frost.dz)
        self.set_static(p_snow, p_soil, p_etr, wetland=wetland, n_depth=n_depth,
                        frost_state={k: getattr(sp, k, None)
                             for k in ("diff_gel", "fs_neige")})
        if self.use_aquifer:
            self._static["k_gw"] = sp.k_gw   # récession aquifère par nœud (1/j)
        return p_snow, p_soil, p_etr

    def _wetland_from_territorial(self, territorial, like):
        """Construit le dict milieu humide isolé par nœud depuis territorial.physical
        (colonnes *_raw agrégées UHRH→troncon par le loader). Retourne None si pas de
        géométrie (wet_a_raw absent). Les nœuds sans MH sont masqués (wmask) et reçoivent
        une géométrie factice positive pour éviter log10(0)=NaN dans le gradient."""
        from meandre.hydrotel.wetland import wetland_geom_vec
        # même priorité que _static_params : les entrées posées par set_land_cover()
        # (chargées du projet Hydrotel) priment sur le territorial, dont AUCUN cache du
        # Québec ne porte wet_a_raw — d'où un module de milieu humide jamais instancié.
        _lc = getattr(self, "_land_cover", None)
        _gp0 = territorial.get_physical
        gp = (lambda k: (_lc[k] if (_lc is not None and k in _lc) else _gp0(k)))
        wet_a = gp("wet_a_raw")
        if wet_a is None:
            return None
        z = lambda k, d: (gp(k) if gp(k) is not None else torch.full_like(like, d))
        area = torch.clamp(z("area_km2_local", 1.0), min=1e-6)   # aire locale du troncon [km2]
        # Valeurs de repli, déclarées dans [wetland] : seulement quand le projet ne porte pas la colonne.
        _wd_max, _wd_frac, _wd_nor = (float(settings.get(k)) for k in ("wetland.max_depth_m", "wetland.area_fraction", "wetland.normal_depth_m"))
        wetdmax = z("wetdmax_raw", _wd_max); frac = z("frac_raw", _wd_frac); wetdnor = z("wetdnor_raw", _wd_nor)
        wet_dra_fr = z("wet_dra_fr_raw", 0.0)
        wet_k = z("ksat_bs_raw", float(settings.get("wetland.bottom_ksat"))); c_ev = z("c_ev_raw", float(settings.get("wetland.evaporation_coefficient"))); c_prod = z("c_prod_raw", float(settings.get("wetland.production_days")))
        # Constante de vidange imposable (R39, voie rapide-lente) : c_prod est la
        # duree de restitution du stock de crue au-dessus du volume normal (defaut
        # SWAT 10 j). L'override permet de tester la retention de quelques semaines
        # sans toucher aux donnees PHYSITEL. None = fidele.
        if getattr(self, "c_prod_override", None) is not None:
            c_prod = torch.full_like(like, float(self.c_prod_override))
        wmask = wet_a > 0.0
        # géométrie factice POSITIVE sur les nœuds sans MH (sinon log10(0)=−inf→NaN
        # dans wetland_geom_vec ; ces nœuds sont masqués en aval de toute façon).
        wet_a_safe = torch.where(wmask, wet_a, torch.ones_like(wet_a))
        wetdmax_s = torch.where(wmask, wetdmax, torch.full_like(wetdmax, _wd_max))
        frac_s = torch.where(wmask, frac, torch.full_like(frac, _wd_frac))
        wetdnor_s = torch.where(wmask, wetdnor, torch.full_like(wetdnor, _wd_nor))
        A, B, wetnvol, wetmxvol = wetland_geom_vec(wet_a_safe, wetdmax_s, frac_s, wetdnor_s)
        return dict(wet_fr_area=torch.clamp(wet_a / area, 0.0, 1.0), hru_ha=area * 100.0,
                    wet_dra_fr=torch.where(wmask, wet_dra_fr, torch.zeros_like(wet_dra_fr)),
                    A=A, B=B, wetnvol=wetnvol, wetmxvol=wetmxvol,
                    wet_k=wet_k, c_ev=c_ev, c_prod=c_prod, wmask=wmask)

    # ── État initial ────────────────────────────────────────────────────
    def init_state(self, n_nodes, theta_init, swe_init_mm=None, device="cpu",
                   dtype=torch.float64) -> HydrotelColumnState:
        sn = snow_init_state(n_nodes, device=device, dtype=dtype)
        z = lambda v: torch.full((n_nodes,), float(v), device=device, dtype=dtype)
        nd = self._static["n_depth"] if self._static else 31
        frost_profile = torch.full((n_nodes, nd), self.frost.temp_ini_base, device=device, dtype=dtype)
        _uh = (torch.zeros(n_nodes, device=device, dtype=dtype) if self.use_hillslope_uh else None)
        return HydrotelColumnState(
            theta1=z(theta_init[0]), theta2=z(theta_init[1]), theta3=z(theta_init[2]),
            snow=sn, frost_profile=frost_profile, wet_vol=torch.zeros(n_nodes, device=device, dtype=dtype),
            uh_s1=(_uh.clone() if _uh is not None else None),
            uh_s2=(_uh.clone() if _uh is not None else None),
            uh_s3=(_uh.clone() if _uh is not None else None),
            uh_s4=(_uh.clone() if _uh is not None else None))

    # ── Adaptateur interface VerticalColumn (pour model.py simulate) ────
    def setup_simulate(self, spatial_params, territorial, node_coords, init_state,
                       continue_state: bool = False):
        """Assemble les params depuis le NeRF et prépare l'état interne riche.

        POURSUIVRE (défaut False, comportement historique). L'état interne de la colonne
        (manteau neigeux par classe, profil de gel multicouche, volume de milieu humide,
        cascade de versant) ne tient pas dans `HydroState` : il vit dans `self._aux`. Un
        appel à `simulate` le reconstruisait donc TOUJOURS à neuf, en ne recopiant que
        les teneurs en eau. Or l'entraînement appelle `simulate` une fois par bloc de 45
        jours : le manteau, le gel et le milieu humide repartaient de zéro six fois par
        an, et l'entraînement n'a jamais simulé d'hiver continu (mesure du 2026-09-03 :
        538,86 mm d'équivalent en eau effacés à une frontière de bloc, voir
        `tests/test_chunk_state_annihilation.py`). Les gradients du facteur de fonte et
        du seuil pluie-neige étaient appris sur des manteaux de deux semaines quand
        l'évaluation juge une trajectoire continue de trois ans.

        Avec `poursuivre=True`, l'état interne est CONSERVÉ et détaché (le détachement
        est ce que fait déjà la troncature du gradient entre blocs) ; seules les teneurs
        en eau sont resynchronisées depuis l'état entrant, qui peut porter une correction
        appliquée en dehors de la colonne. Les paramètres sont toujours relus du champ,
        qui a bougé entre deux blocs.
        """
        # NAPPE DE DUPUIT-BOUSSINESQ PAR TRONCON (2026-11-19, groundwater.dupuit_boussinesq). Le debit de base
        # d'un aquifere de versant de longueur L, conductivite K, charge moyenne h au-dessus du lit, vaut
        # q = 2 K h^2 / L^2 par unite de surface ; la loi uniforme k_b (h / h_ref)^2 en est le cas ou K / L^2
        # est le meme partout. K vient du champ (K_aquifer, m/j), L du GRHQ (groundwater.hillslope_length_table).
        self._boussinesq_coeff = None
        # ROC TIRE DE LA LITHOLOGIE (2026-11-20, groundwater.rock_table) : la conductivite du reservoir sous le sol
        # est celle du roc du troncon, lue dans une table et non apprise ; K_aquifer ne sert plus. La porosite de
        # drainage reste celle de la recette, uniforme (groundwater.specific_yield) : l'amplitude mesuree aux puits
        # ne depend ni du roc ni des depots (R598), et la valeur publiee du roc sain (0,01) ne laisse que 37 mm de
        # stock, avec lequel le debit de secheresse tombe a 0,008 de la moyenne de juin au banc fictif (R609).
        self._rock_k = self._rock_porosity = None
        if settings.get("groundwater.rock_table"):
            _k, _ = rock_properties_at(node_coords)
            self._rock_k = _k.to(spatial_params.K_sat_1.device, spatial_params.K_sat_1.dtype)
        if settings.get("groundwater.dupuit_boussinesq"):
            length = hillslope_length_at(node_coords).to(spatial_params.K_aquifer.device, spatial_params.K_aquifer.dtype)
            # Sous le roc tire de la lithologie, la conductivite laterale est celle de la matrice multipliee par le
            # facteur de versant du champ, le meme que celui des couches du sol (BASE_DUPUIT) : a l'echelle du versant
            # l'eau circule par les fractures et les voies rapides, pas par la matrice (banc fictif du 2026-11-20 :
            # a la conductivite de matrice, le debit de secheresse tombe a 0,003 de la moyenne de juin).
            _k_lateral = spatial_params.K_aquifer if self._rock_k is None else self._rock_k * spatial_params.hillslope_factor
            self._boussinesq_coeff = 2.0 * _k_lateral / length.pow(2)
        # AIRE SATUREE COMMANDEE PAR LA NAPPE (column.saturated_area_law = water_table, 2026-11-25) : distribution de
        # ln(a / tan beta) du troncon et longueur de versant, lues une fois ; la part saturee se calcule chaque jour sur la charge de la veille.
        self._saturation_index = None
        if settings.get("column.saturated_area_law") == "water_table":
            if not settings.get("groundwater.dupuit_boussinesq") or self._water_table is None:
                raise ValueError("column.saturated_area_law = 'water_table' demande la nappe libre de Dupuit-Boussinesq (groundwater.water_table, groundwater.dupuit_boussinesq)")
            from meandre.vertical.saturated_area import saturation_index_at
            _lam, _logf = saturation_index_at(node_coords)
            _dev = spatial_params.K_sat_1.device
            self._saturation_index = (_lam.to(_dev), _logf.to(_dev), hillslope_length_at(node_coords).to(_dev))
        elif settings.get("column.saturated_area_law") != "surface_layer":
            raise ValueError(f"column.saturated_area_law inconnu : {settings.get('column.saturated_area_law')}")
        self.params_from_nerf(spatial_params, territorial, node_coords)
        # REGLAGES SANS EFFET (audit du 2026-12-01) : ce que la recette pose et qu'aucun module actif ne lit, imprime une fois.
        if not getattr(self, "_inert_checked", False):
            self._inert_checked = True
            from meandre.vertical.inert_settings import inert_settings
            for _message in inert_settings(getattr(self, "soil_profile", None)):
                print(f"[colonne] AVERTISSEMENT reglage sans effet : {_message}", flush=True)
        # ROC FRACTURE SOUS LE PROFIL (groundwater.fractured_rock, 2026-11-28) : porosite de drainage et conductivite de la table du
        # roc, epaisseur sortie du champ, conductivite laterale du roc multipliee par le facteur de versant comme sous la nappe libre.
        self._fractured = None
        if settings.get("groundwater.fractured_rock"):
            if not settings.get("column.bedrock_depth_table") or not settings.get("groundwater.rock_table") or self.use_aquifer:
                raise ValueError("groundwater.fractured_rock demande column.bedrock_depth_table, groundwater.rock_table et groundwater.aquifer faux")
            _k, _n = rock_properties_at(node_coords)
            _dev, _dt = spatial_params.K_sat_1.device, spatial_params.K_sat_1.dtype
            _soil = self._static["soil"]
            self._fractured = dict(porosity=_n.to(_dev, _dt), thickness=spatial_params.rock_layer_thickness, k_lateral=_k.to(_dev, _dt) * spatial_params.hillslope_factor, sin_slope=torch.sin(torch.atan(torch.as_tensor(_soil["slope"], device=_dev, dtype=_dt))), length=hillslope_length_at(node_coords).to(_dev, _dt))
        n = init_state.theta1.shape[0]
        dev, dt = init_state.theta1.device, init_state.theta1.dtype
        previous = getattr(self, "_aux", None)
        if (continue_state and previous is not None
                and getattr(previous, "theta1", None) is not None
                and previous.theta1.shape[0] == n):
            aux = previous.detach()
            aux.theta1, aux.theta2, aux.theta3 = (init_state.theta1, init_state.theta2,
                                                  init_state.theta3)
            if self.slices_start_hook is not None:
                self.slices_start_hook(aux)
            self._aux = aux
            return
        aux = self.init_state(n, theta_init=(0.0, 0.0, 0.0), device=dev, dtype=dt)
        aux.theta1, aux.theta2, aux.theta3 = init_state.theta1, init_state.theta2, init_state.theta3
        # Depart a froid : lu par _reconciled_slices pour le depart sature sous le lit (column.cold_start_saturated_below_bed).
        aux.cold = bool(getattr(init_state, "cold", False))
        # volume initial du milieu humide depuis le territorial si dispo (sinon 0)
        wv0 = territorial.get_physical("wet_vol_init_raw")
        if wv0 is not None:
            aux.wet_vol = wv0.to(dev).to(dt)
        if self.slices_start_hook is not None:
            self.slices_start_hook(aux)
        self._aux = aux

    def detach_aux(self):
        if getattr(self, "_aux", None) is not None:
            self._aux = self._aux.detach()

    def _reconciled_slices(self, state, pso):
        """Teneurs des tranches au debut du jour : celles de l'etat, corrigees de ce qui a change theta2 ou theta3 hors du sol (prelevement
        souterrain, rejet), reporte sur les tranches qui les recouvrent au prorata de l'epaisseur recouverte ; sans changement exterieur la
        correction est nulle. Sans etat de tranches, tranches qui conservent l'eau des couches 2 et 3."""
        from meandre.vertical.deep_slices import layers_from_slices, overlap_weights, slices_from_layers
        _z2, _z3 = pso["z2"], pso["z3"]
        _sl = state.slices
        if _sl is None or _sl.shape != (state.theta2.shape[0], self.deep_slices):
            _sl = slices_from_layers(state.theta2, state.theta3, _z2, _z3, self.deep_slices)
            if getattr(state, "cold", False) and settings.get("column.cold_start_saturated_below_bed") and pso.get("river_bed_depth_m") is not None:
                _before = float(_sl.mean())
                _sl = saturated_below_bed(_sl, pso["z1"], _z2, _z3, pso["river_bed_depth_m"], pso["thetas3"])
                print(f"[depart] tranches saturees sous le lit : teneur moyenne des tranches {_before:.3f} -> {float(_sl.mean()):.3f}", flush=True)
            elif settings.get("column.cold_start_saturated_below_bed"):
                print(f"[depart] tranches construites sans saturation sous le lit (etat a froid : {getattr(state, 'cold', 'absent')}, lit : {pso.get('river_bed_depth_m') is not None})", flush=True)
            return _sl
        _w2, _w3, _dz = overlap_weights(_z2, _z3, self.deep_slices)
        _m2, _m3 = layers_from_slices(_sl, _z2, _z3)
        return _sl + ((state.theta2 - _m2)[:, None] * _w2 + (state.theta3 - _m3)[:, None] * _w3) / _dz[:, None]

    def column_step(self, enriched, state, doy=None, return_diagnostics=False,
                    gw_withdrawal_mm=None, **_):
        """Un pas, interface ColumnOutput. enriched[:, :6] = P,Tmin,Tmax,Rn,u2,ea.
        theta est re-synchronisé depuis `state` (pour intégrer une éventuelle
        correction résiduelle), le reste de l'état riche est interne (self._aux).
        gw_withdrawal_mm : prélèvement/rejet souterrain (mm/j, +ajout/−retrait)."""
        from meandre.utils.state import ColumnOutput
        a = self._aux
        a.theta1, a.theta2, a.theta3 = state.theta1, state.theta2, state.theta3
        # DIAGNOSTIC (2026-09-26) : detache chaque jour les parties nommees de l'etat
        # (theta, neige, gel, mh), pour localiser le compartiment dont la recurrence fait
        # exploser le gradient. MEANDRE_DETACHE_JOUR vide : sans effet.
        _dj = settings.get("debug.detach_day")
        if _dj:
            _dj = set(_dj.split(","))
            if "theta" in _dj:
                a.theta1, a.theta2, a.theta3 = a.theta1.detach(), a.theta2.detach(), a.theta3.detach()
            if "neige" in _dj and isinstance(a.snow, dict):
                a.snow = {k: (tuple(x.detach() if torch.is_tensor(x) else x for x in v) if isinstance(v, tuple) else (v.detach() if torch.is_tensor(v) else v)) for k, v in a.snow.items()}
            if "gel" in _dj and torch.is_tensor(a.frost_profile):
                a.frost_profile = a.frost_profile.detach()
            if "mh" in _dj and torch.is_tensor(a.wet_vol):
                a.wet_vol = a.wet_vol.detach()
            if "tranches" in _dj and torch.is_tensor(a.slices):
                a.slices = a.slices.detach()
        P, tmin, tmax = enriched[:, 0], enriched[:, 1], enriched[:, 2]
        Rn, u2, ea = enriched[:, 3], enriched[:, 4], enriched[:, 5]
        canopy_new = state.canopy_storage
        canopy_available = None
        rain_for_snow = snow_for_snow = None
        if settings.get("column.canopy_interception"):
            # Le stockage est rapporte a tout le troncon. La pluie qui ne tient pas
            # dans le couvert rejoint le sol le jour meme; l'eau retenue s'evapore
            # avant le sol a la demande de Penman, puis le reste est conserve.
            soil = self._static["soil"]
            f_forest = soil.get("canopy_forest_fraction")
            f_agri = soil.get("canopy_agriculture_fraction")
            if f_forest is None or f_agri is None:
                raise RuntimeError("interception activee sans fractions de couvert")
            capacity = (f_forest * float(settings.get("column.canopy_forest_capacity_mm"))
                        + f_agri * float(settings.get("column.canopy_agriculture_capacity_mm")))
            # On reprend exactement la partition de phase de forward(). Intercepter
            # la precipitation totale aurait aussi retire de la neige lors d'un pas
            # mixte, ce qui est une perte de masse et une mauvaise physique.
            rain_for_snow, snow_for_snow = self._split_precip(P, tmin, tmax, ea=ea)
            cover = torch.clamp(f_forest + f_agri, 0.0, 1.0)
            stored = state.canopy_storage
            if settings.get("column.canopy_snow_interception"):
                # NEIGE INTERCEPTEE (2026-12-01, audit physique). Chargement de Hedstrom et Pomeroy (1998) sur le couvert forestier,
                # I <- I + (I_max - I)(1 - exp(-f_foret S / I_max)), I_max = f_foret x column.canopy_snow_capacity_mm. La neige retenue rejoint le
                # meme reservoir que la pluie interceptee et s'en va par la demande du couvert mouille (sublimation au taux de Penman) ; au-dessus
                # de la capacite de pluie, elle tombe au sol en neige les jours ou tmax depasse 0 degre, et sinon a raison de
                # column.canopy_snow_unloading_per_day par jour.
                stored, snow_for_snow = intercept_snow(stored, snow_for_snow, f_forest, capacity, tmax, float(settings.get("column.canopy_snow_capacity_mm")), float(settings.get("column.canopy_snow_unloading_per_day")))
            captured = torch.minimum(rain_for_snow * cover, torch.clamp(capacity - stored, min=0.0))
            rain_for_snow = rain_for_snow - captured
            canopy_new = stored + captured
            canopy_available = (canopy_new, cover)
        # Fonte ETI : courte longueur d'onde incidente brute = canal FB (index 6).
        sw_in = enriched[:, self.sw_channel] if self.sw_channel is not None else None
        # Facteur de gradient pour le drainage profond, lu sur la nappe de la veille.
        self._l3_gradient = None
        self._water_table_distance = None
        if self._water_table is not None and settings.get("groundwater.deep_drainage_gradient") == "darcy":
            _p = self._water_table
            _z_previous_day = self._bed_depth(state.S_gw) - state.S_gw / (1000.0 * (_p["sy"] if getattr(self, "_rock_porosity", None) is None else self._rock_porosity))
            _soil = self._static["soil"]
            self._water_table_distance = _z_previous_day - (_soil["z1"] + _soil["z2"] + 0.5 * _soil["z3"])
        elif self._water_table is not None and self._water_table.get("coupling", 0.0) > 0.0:
            _p = self._water_table
            _z_previous_day = self._bed_depth(state.S_gw) - state.S_gw / (1000.0 * (_p["sy"] if getattr(self, "_rock_porosity", None) is None else self._rock_porosity))
            # Profondeur de la base du sol, sous laquelle la nappe doit se tenir pour que
            # le drainage garde son gradient. `couplage` est l'epaisseur, en metres, sur
            # laquelle le facteur passe de 0 a 1 : c'est la frange capillaire effective.
            _soil = self._static["soil"]
            _z_soil = _soil["z1"] + _soil["z2"] + _soil["z3"]
            self._l3_gradient = torch.clamp((_z_previous_day - _z_soil) / _p["coupling"], 0.0, 1.0)
        if getattr(self, "_fractured", None) is not None:
            # Roc fracture : la percolation de la couche 3 garde la part non saturee du roc de la veille, 1 - S / S_max.
            from meandre.vertical.fractured_rock import percolation_gradient
            _fr = self._fractured
            self._l3_gradient = percolation_gradient(state.S_gw, _fr["porosity"], _fr["thickness"])
        # Stock de nappe de la VEILLE, en millimetres : la recharge du jour y entre plus bas. Il est
        # la manette des formes d'aire saturee du profil de sol declare, comme SPILL_GW (R447) :
        # une nappe qui tient l'etiage haut elargit l'aire ruisselante. Pose avant l'appel au sol.
        self._day_s_gw = state.S_gw if self._water_table is not None else None
        prod, a, diag = self.forward(P, tmin, tmax, Rn, u2, ea,
                                     doy if doy is not None else 1, a, sw_in=sw_in,
                                     rain=rain_for_snow, snow_part=snow_for_snow, canopy_available=canopy_available)
        if canopy_available is not None:
            canopy_new = canopy_new - diag["etr_canopy"]
            diag["canopy_storage"] = canopy_new
        self._aux = a
        # Prélèvements/rejets SOUTERRAINS. La colonne Hydrotel fidèle n'a pas de
        # réservoir d'aquifère restituant (cf. C++ : la recharge fuit, le baseflow
        # pb est généré instantanément depuis le drainage L3). Un prélèvement
        # souterrain intercepte donc l'eau qui serait devenue baseflow CE JOUR :
        # on l'applique à pb (et donc à prod = ps_surf+ph+pb), borné >= 0. Signe :
        # +ajout (recharge artificielle/rejet), −retrait (pompage), cohérent avec
        # WithdrawalData/AquiferModule. forward() (validé décimale) reste intouché.
        pb = diag["prod_base"]
        # La RECHARGE est le drainage profond de la couche 3 AVANT l'aquifère : c'est
        # un livrable du projet (la réalité québécoise se compte en dizaines à centaines
        # de mm/an), pas un sous-produit. Elle était rendue à ZÉRO EN DUR plus bas, si
        # bien qu'un diagnostic pouvait afficher 0 mm/an pendant que la nappe fournissait
        # 27 % du débit (mesuré le 2026-08-19).
        recharge_mm = pb
        if self.use_aquifer:
            # AQUIFÈRE RESTITUANT : le drainage L3 (pb) RECHARGE un réservoir linéaire
            # au lieu de sortir instantanément. Soutien d'étiage + prélèvement souterrain
            # agissent sur la VRAIE réserve (cf. AquiferModule). k_gw par nœud, GRACE le
            # contraint. prod = ps_surf+ph+pb -> on remplace pb par le baseflow retardé.
            kgw = self._static.get("k_gw")
            if self._water_table is not None:
                # La profondeur de la surface libre se DÉDUIT du stock, l'application étant
                # affine : z = z_riv − S / (1000 Sy). Aucun champ d'état nouveau, donc les
                # points de reprise restent lisibles.
                p = self._water_table
                sy = torch.full_like(pb, p["sy"]) if getattr(self, "_rock_porosity", None) is None else self._rock_porosity.to(pb.dtype)
                z = self._bed_depth(pb) - state.S_gw / (1000.0 * sy)
                # La demande atmosphérique vient de la colonne elle-même, pas d'une saison
                # imposée : c'est la même ETP qui sèche le sol au-dessus.
                if getattr(self, "_water_table_learned", False):
                    _kb_t = torch.exp(self.nappe_log_kb).to(pb.dtype)
                    _ef_t = torch.sigmoid(self.nappe_logit_efrac).to(pb.dtype)
                    self.free_water_table.exponent = 1.0 + torch.exp(self.nappe_log_exp1).to(pb.dtype)
                else:
                    _kb_t = torch.tensor(p["k_b"], dtype=pb.dtype, device=pb.device)
                    _ef_t = torch.tensor(p["e_frac"], dtype=pb.dtype, device=pb.device)
                _h_ref = p["h_ref"]
                if getattr(self, "_boussinesq_coeff", None) is not None:
                    # q = 2 K h^2 / L^2 : coefficient par troncon, charge de reference 1 m, exposant 2.
                    _kb_t, _h_ref = self._boussinesq_coeff.to(pb.dtype), 1.0
                    self.free_water_table.exponent = 2.0
                _rise_law = settings.get("groundwater.capillary_rise")
                if _rise_law == "extraction":
                    e_max = torch.clamp(diag["etp"], min=0.0) * _ef_t / 1000.0
                    # Plafond par la demande restante (2026-11-18) : l'extraction s'ajoutait a l'ETR du sol sans regarder
                    # la demande deja satisfaite, si bien que l'ETR totale pouvait depasser l'ETP.
                    if settings.get("groundwater.extraction_capped_by_demand"):
                        e_max = torch.minimum(e_max, torch.clamp(diag["etp"] - diag["etr"], min=0.0) / 1000.0)
                elif _rise_law == "darcy":
                    e_max = None
                else:
                    raise ValueError(f"groundwater.capillary_rise inconnu : {_rise_law!r} (attendu extraction ou darcy)")
                # REMONTEE CAPILLAIRE (groundwater.capillary_rise = darcy, 2026-11-26) : Darcy stationnaire de la nappe de la veille
                # (profondeur z) vers le milieu de la couche 3, apres le pas du sol ; l'eau entre dans la couche 3, que la transpiration
                # prend ensuite normalement, et sort de la nappe par la recharge nette. Flux en m par unite de surface de SOL, d'ou fsa
                # pour la nappe, rapportee au troncon comme le drainage pb.
                _rise = torch.zeros_like(pb)
                if _rise_law == "darcy":
                    if settings.get("column.retention") != "van_genuchten":
                        raise ValueError("groundwater.capillary_rise = 'darcy' demande column.retention = 'van_genuchten'")
                    from meandre.vertical.water_table import capillary_rise
                    _soil = self._static["soil"]
                    _q_up = capillary_rise(a.theta3, z - (_soil["z1"] + _soil["z2"] + 0.5 * _soil["z3"]), _soil["z3"], _soil["thetas3"], _soil["theta_r3"], _soil["vg_n3"], _soil["vg_alpha3"], _soil["ks3"] * 24.0, settings.get("column.interlayer_conductivity"))
                    a.theta3 = a.theta3 + _q_up / _soil["z3"]
                    _rise = _q_up * _soil["fsa"] * 1000.0
                    diag["capillary_rise_mm"] = _rise
                prel = None if gw_withdrawal_mm is None else -gw_withdrawal_mm / 1000.0
                # Prélèvement souterrain net (mm/j, positif quand on retire) : il quitte la nappe sans
                # passer par la rivière ; l'audit du bilan le compte parmi les sorties (R527).
                if gw_withdrawal_mm is not None:
                    diag["gw_withdrawal_mm"] = -gw_withdrawal_mm
                # CONNECTIVITE VERSANT-RIVIERE (2026-11-09, R515) : l'ecoulement hypodermique n'atteint
                # la riviere que sur la part c = min(1, h / h_c) du versant connectee par la nappe, h la
                # charge de la veille au-dessus du lit ; le reste recharge la nappe. Bassin humide, l'eau
                # d'orage file a la riviere ; bassin sec, elle soutient l'etiage. Bilan ferme.
                _h_c = float(settings.get("groundwater.connectivity_head_m"))
                _divert = torch.zeros_like(pb)
                if _h_c > 0.0:
                    _head = torch.clamp(self._bed_depth(pb) - z, min=0.0)
                    _conn = torch.clamp(_head / _h_c, max=1.0)
                    _divert = (1.0 - _conn) * diag["prod_hypo"]
                    prod = prod - _divert
                    diag["prod_hypo"] = diag["prod_hypo"] - _divert
                    recharge_mm = pb + _divert
                if _rise_law == "darcy":
                    # Recharge nette : drainage profond moins remontee capillaire ; le bilan de la nappe ferme sur elle.
                    recharge_mm = pb + _divert - _rise
                z_new, q_m, e_m = self.free_water_table(
                    z, (pb + _divert - _rise) / 1000.0, sy, torch.ones_like(pb) * _kb_t,
                    self._bed_depth(pb), torch.full_like(pb, _h_ref),
                    e_max, torch.full_like(pb, p["z_ext"]), withdrawal=prel)
                Q_bf = q_m * 1000.0
                # MEMOIRE DU DEFICIT (2026-11-10, R528) : le stock peut devenir negatif quand le pompage
                # ou l'evapotranspiration tirent la nappe sous le lit de la riviere ; le debit de base
                # reste nul tant que la recharge n'a pas comble ce deficit. Borne a zero, le stock
                # effacait chaque jour l'eau tiree sous le lit (80 % du pompage souterrain de la
                # Chateauguay venait de nulle part).
                S_gw_new = (self._bed_depth(pb) - z_new) * sy * 1000.0
                # L'eau évaporée depuis la zone saturée est une SORTIE ATMOSPHÉRIQUE : sans
                # elle au bilan, l'audit de fermeture lirait une fuite du volume de la nappe.
                etr_water_table = e_m * 1000.0
                diag["etr_nappe"] = etr_water_table
                diag["etr"] = diag["etr"] + etr_water_table
                diag["profondeur_nappe_m"] = z_new
            else:
                Q_bf, S_gw_new = self.aquifer(pb, state.S_gw, kgw, gw_withdrawal=gw_withdrawal_mm)
                if gw_withdrawal_mm is not None:
                    diag["gw_withdrawal_mm"] = -gw_withdrawal_mm
            prod = prod - pb + Q_bf
            diag["prod_base"] = Q_bf
            diag["lateral_mm"] = prod
        else:
            S_gw_new = state.S_gw
            if getattr(self, "_fractured", None) is not None:
                # ROC FRACTURE (groundwater.fractured_rock, 2026-11-28) : la percolation de la couche 3 (pb) recharge le roc au lieu de sortir
                # le jour meme ; le roc se vide vers la riviere par Dupuit-Forchheimer ; un prelevement souterrain est pris dans le roc,
                # le reste dans la couche 3 plus bas.
                from meandre.vertical.fractured_rock import step as _rock_step
                _fr = self._fractured
                _demand = None if gw_withdrawal_mm is None else torch.clamp(-gw_withdrawal_mm, min=0.0)
                S_gw_new, Q_rock, _taken_rock = _rock_step(state.S_gw, pb, _fr["porosity"], _fr["thickness"], _fr["k_lateral"], _fr["sin_slope"], _fr["length"], withdrawal=_demand, n_substep=int(settings.get("groundwater.water_table_substeps")))
                prod = prod - pb + Q_rock
                diag["prod_base"] = Q_rock
                diag["lateral_mm"] = prod
                diag["rock_storage_mm"] = S_gw_new
                if gw_withdrawal_mm is not None:
                    # Rejets (positifs) au roc ; part du pompage que le roc n'a pas fournie, a la couche 3.
                    _rejection = torch.clamp(gw_withdrawal_mm, min=0.0)
                    S_gw_new, _q_rej, _ = _rock_step(S_gw_new, _rejection, _fr["porosity"], _fr["thickness"], _fr["k_lateral"], _fr["sin_slope"], _fr["length"], n_substep=1, dt=0.0)
                    prod = prod + _q_rej
                    diag["prod_base"] = diag["prod_base"] + _q_rej
                    diag["lateral_mm"] = prod
                    gw_withdrawal_mm = -(_demand - _taken_rock)
                    diag["gw_withdrawal_rock_mm"] = _taken_rock - _rejection
            if gw_withdrawal_mm is not None and settings.get("column.bedrock_depth_table"):
                # Prelevement souterrain pris dans l'eau de la couche 3, qui porte la zone saturee jusqu'au roc : borne par l'eau
                # au-dessus de la teneur residuelle, un rejet (positif) entre sans borne ; la part non satisfaite n'est pas prelevee.
                # La hauteur prelevee est rapportee a l'aire locale du troncon (model.py), la teneur de la couche 3 a la surface de sol :
                # sous column.withdrawal_on_reach_area, on divise par la fraction de sol fsa pour que le troncon perde exactement le
                # prelevement (meme convention que l'ETR) ; sinon il n'en perdait que fsa fois (audit du 2026-12-01).
                _soil = self._static["soil"]
                a.theta3, _taken = withdraw_from_layer3(a.theta3, _soil["theta_r3"], _soil["z3"], _soil["fsa"], gw_withdrawal_mm, bool(settings.get("column.withdrawal_on_reach_area")))
                diag["gw_withdrawal_mm"] = -_taken
                if "gw_withdrawal_rock_mm" in diag:
                    diag["gw_withdrawal_mm"] = diag["gw_withdrawal_mm"] + diag["gw_withdrawal_rock_mm"]
            elif gw_withdrawal_mm is not None:
                pb_new = torch.clamp(pb + gw_withdrawal_mm, min=0.0)
                prod = prod + (pb_new - pb)
                diag["prod_base"] = pb_new
                diag["lateral_mm"] = prod
        new_state = HydroState(
            theta1=a.theta1, theta2=a.theta2, theta3=a.theta3,
            swe=diag["couvert_nival_mm"], t_soil=a.frost_profile[:, 0],
            canopy_storage=canopy_new, wetland_storage=state.wetland_storage,
            S_gw=S_gw_new, T_water=state.T_water,
            cold_content=state.cold_content, gdd_cum=state.gdd_cum)
        return ColumnOutput(
            lateral_inflow=prod, state=new_state, snowmelt=diag["apport"],
            recharge=recharge_mm, Q_baseflow=diag["prod_base"],
            # Sans diagnostics complets, on rend quand meme les grandeurs dont depend la PHYSIQUE
            # du modele : evaporation des lacs routes, de l'eau libre, reservoir d'eau libre
            # (2026-10-04). Avant, ces termes s'eteignaient silencieusement dans toute
            # simulation sans diagnostics, dont l'evaluation du pilote regional.
            diag=(diag if return_diagnostics else {k: diag[k] for k in ("etp", "etp_eau", "apport", "ruiss_eau_mm", "ruiss_declare_mm", "prod_fast") if k in diag}))

    def initial_water_table_storage(self, node_coords, storage):
        """Stock de nappe (mm) d'un départ à froid tiré de groundwater.initial_depth_table : S = (z_riv − z) × 1000 × Sy,
        l'inverse exact de la profondeur que la colonne relit chaque jour. Un troncon absent de la table garde `storage`."""
        if self._water_table is None:
            raise ValueError("groundwater.initial_depth_table demande la nappe libre (groundwater.water_table)")
        p = self._water_table
        depth = initial_water_table_depth_at(node_coords).to(device=storage.device)
        sy = torch.full_like(depth, p["sy"]) if getattr(self, "_rock_porosity", None) is None else self._rock_porosity.to(depth)
        known = torch.isfinite(depth)
        if not getattr(self, "_initial_depth_reported", False):
            print(f"[nappe] depart lu dans {settings.get('groundwater.initial_depth_table')} : {int(known.sum())} troncons sur {depth.numel()}, "
                  f"profondeur moyenne {float(depth[known].mean()) if bool(known.any()) else float('nan'):.2f} m ; les autres partent a froid", flush=True)
            self._initial_depth_reported = True
        start = ((self._bed_depth(depth) - torch.where(known, depth, torch.zeros_like(depth))) * 1000.0 * sy).to(storage.dtype)
        return torch.where(known, start, storage)

    def _bed_depth(self, like):
        """Profondeur du lit sous la surface (m), par tronçon si groundwater.river_depth_table l'a posée (set_river_depth), sinon la valeur uniforme de la nappe libre, au format de `like`."""
        bed = getattr(self, "_river_depth", None)
        if bed is None:
            return torch.full_like(like, self._water_table["z_riv"])
        return bed.to(device=like.device, dtype=like.dtype).expand_as(like)

    def set_river_depth(self, depth):
        """Pose la profondeur du lit par tronçon (tenseur (n,), m) ; None revient à la valeur uniforme groundwater.river_depth_m (groundwater.river_depth_table, 2026-11-27)."""
        self._river_depth = None if depth is None else torch.as_tensor(depth, dtype=torch.float32)

    def enable_free_water_table(self, sy=0.05, k_b=2.0e-3, z_riv=8.0, h_ref=4.0, e_frac=0.35,
                            z_ext=9.0, exponent=2.0, n_substep=None, coupling=None, learned=None):
        """Remplace le réservoir restituant par une nappe libre, paramètres uniformes.

        Valeurs par défaut issues du banc du 2026-09-18 : temps de réponse de 100 jours,
        porosité de drainage du till et du roc fracturé, profondeur d'extinction supérieure
        à celle où la nappe s'établit. `e_frac` est la part de l'évapotranspiration
        potentielle que la zone saturée peut fournir quand la surface libre affleure.
        """
        from meandre.vertical.water_table import WaterTable

        # Sous-pas, couplage et apprentissage : réglages déclarés de [groundwater] quand l'appelant ne les pose pas.
        n_substep = settings.get("groundwater.water_table_substeps") if n_substep is None else n_substep
        coupling = settings.get("groundwater.water_table_coupling") if coupling is None else coupling
        learned = settings.get("groundwater.water_table_learned") if learned is None else learned
        self.free_water_table = WaterTable(n_substep=n_substep, exponent=exponent)
        self._water_table = dict(sy=float(sy), k_b=float(k_b), z_riv=float(z_riv),
                           h_ref=float(h_ref), e_frac=float(e_frac), z_ext=float(z_ext),
                           coupling=float(coupling))
        # NAPPE APPRISE (2026-09-30). Conductance, extraction et exposant etaient des
        # constantes posees par variable d'environnement : aucun terme de perte ne pouvait
        # les deplacer, et le plancher d'etiage en depend entierement (R234). Trois scalaires
        # par bassin, bornes par leur forme : k_b > 0, e_frac dans ]0, 1[, exposant > 1.
        self._water_table_learned = bool(learned)
        if learned:
            import math as _mn
            self.nappe_log_kb = nn.Parameter(torch.tensor(_mn.log(float(k_b))))
            self.nappe_logit_efrac = nn.Parameter(torch.tensor(_mn.log(float(e_frac) / (1.0 - float(e_frac)))))
            self.nappe_log_exp1 = nn.Parameter(torch.tensor(_mn.log(max(float(exponent) - 1.0, 1e-3))))

    def water_table_values(self) -> dict:
        """Constantes de la nappe en vigueur, apprises ou posées."""
        p = dict(self._water_table or {})
        if getattr(self, "_water_table_learned", False):
            p["k_b"] = float(torch.exp(self.nappe_log_kb))
            p["e_frac"] = float(torch.sigmoid(self.nappe_logit_efrac))
            p["exposant"] = 1.0 + float(torch.exp(self.nappe_log_exp1))
        else:
            p["exposant"] = float(getattr(self.free_water_table, "exponent", 2.0)) if getattr(self, "free_water_table", None) is not None else None
        return p

    # ── Split de phase pluie/neige FIDÈLE (THIESSEN::PassagePluieNeige, thiessen1.cpp:259-279) ──
    def _split_precip(self, P, tmin, tmax, ea=None):
        """Partition graduée pluie/neige au pas journalier. taux = fraction PLUIE :
        0 si tmax<seuil (tout neige), 1 si tmin>=seuil (tout pluie), sinon
        (tmax-seuil)/(tmax-tmin). Retourne (pluie, neige) en SWE (snow.py convertit
        en hauteur en interne). Seuil = t_neige_seuil (DELISLE 0°C).

        MODE BULBE HUMIDE (opt-in, `split_mode = "wet_bulb"`, 2026-08-22). Remarque
        d'Essi sur R35 : un seuil AIR calibre par region (+0.3 sur OUTV) est un
        parametre regional de plus, alors qu'on veut se defaire de la notion de
        region. La variable physique du partage est la temperature du BULBE HUMIDE :
        un flocon dans l'air sec refroidit par evaporation et survit a +2 ou +3
        degres, dans l'air sature il fond des 0. Jennings et al. 2018 (Nat. Comm.)
        mesurent des seuils AIR de 0.6 a 3.8 degres a travers l'hemisphere, dont la
        variance est essentiellement l'humidite : un seuil unique en bulbe humide
        absorbe la geographie SANS parametre regional. Verifie sur nos 6 regions :
        le seuil Twb equivalent au +0.3 air d'OUTV tient dans [-1.0, -0.7] partout
        (air : il varierait avec l'humidite). Twb par Stull 2011 (valide -20..50
        degres, HR > 5 %), HR reconstruite de e_a deja present dans le forcage.
        Les bornes tmin/tmax gardent leur role de partage INTRA-JOUR ; c'est le
        SEUIL qui se deplace de l'air vers le bulbe humide : s_eff = seuil + (T - Twb),
        ce qui revient a comparer Twb au seuil en gardant la graduation journaliere."""
        s = self.t_neige_seuil
        if getattr(self, "split_mode", "air") == "wet_bulb" and ea is not None:
            T = (tmin + tmax) / 2.0
            es = 0.6108 * torch.exp(17.27 * T / (T + 237.3))          # kPa, sur eau
            rh = torch.clamp(ea / es, 0.05, 1.0) * 100.0              # %
            twb = (T * torch.atan(0.151977 * torch.sqrt(rh + 8.313659))
                   + torch.atan(T + rh) - torch.atan(rh - 1.676331)
                   + 0.00391838 * rh ** 1.5 * torch.atan(0.023101 * rh) - 4.686035)
            s = s + (T - twb)     # comparer Twb au seuil == relever le seuil AIR de T-Twb
        rain_fraction = torch.clamp((tmax - s) / (tmax - tmin + 1e-6), 0.0, 1.0)   # fraction pluie
        rain_fraction = torch.where(tmax < s, torch.zeros_like(rain_fraction), rain_fraction)
        rain_fraction = torch.where(tmin >= s, torch.ones_like(rain_fraction), rain_fraction)
        return rain_fraction * P, (1.0 - rain_fraction) * P   # pluie (SWE), neige (SWE)

    def declare_soil_profile(self, profile):
        """Pose un profil de sol declare et cree un scalaire appris par parametre `learn`.

        Chaque parametre appris devient `soil_learn_<i>_<cle>`, logarithme de la valeur en
        unites internes (heures, metres par heure), parti de la valeur declaree ; le profil
        le nomme a la place du nombre et `resolved` le substitue a chaque pas (2026-10-01).
        """
        import math as _m
        from dataclasses import replace as _replace
        field_names = []
        procs = []
        for i, proc in enumerate(profile.processes):
            params = dict(proc.params)
            ceiling_value = proc.ceiling
            for key in proc.learn:
                field_name = f"soil_learn_{i}_{key}"
                start = float(ceiling_value) if key == "ceiling" else float(params[key])
                self.register_parameter(field_name, nn.Parameter(torch.tensor(_m.log(start))))
                field_names.append(field_name)
                if key == "ceiling":
                    ceiling_value = field_name
                else:
                    params[key] = field_name
            procs.append(_replace(proc, params=params, ceiling=ceiling_value))
        self._soil_learn_names = tuple(field_names)
        self.soil_profile = type(profile)(layers=profile.layers, processes=tuple(procs))
        return field_names

    def soil_learned_values(self) -> dict:
        """Valeurs en vigueur des parametres appris du profil, en unites lisibles."""
        out = {}
        for field_name in getattr(self, "_soil_learn_names", ()):
            v = float(torch.exp(getattr(self, field_name)).detach())
            if field_name.endswith("_tau"):
                out[field_name] = (v / 24.0, "jours")
            elif field_name.endswith("_ceiling"):
                out[field_name] = (v * 24.0 * 1000.0, "mm/j")
            else:
                out[field_name] = (v, "")
        return out

    def set_phenology(self, ph: dict | None):
        """Profils phénologiques par classe, {classe: (jours, indice_foliaire,
        profondeur_racinaire)}, en général chargés du projet Hydrotel par
        load_phenologie(). Priment sur les tables codées en dur _LEAF/_ROOT."""
        self._pheno = ph

    def set_vg_residual(self, theta_r_1, theta_r_deep) -> None:
        """Teneur résiduelle de van Genuchten par tronçon (column.vg_direct) : couche 1, et sol profond (couches 2 et 3, tranches), en m3/m3, tirées de la classe de texture du tronçon ; non apprises."""
        self.vg_residual = {"1": torch.as_tensor(theta_r_1, dtype=torch.float32), "deep": torch.as_tensor(theta_r_deep, dtype=torch.float32)}

    def set_land_cover(self, lc: dict | None):
        """Fractions d'occupation du sol BRUTES par nœud (clés `f_*_raw`), en général
        chargées de PHYSITEL par load_occupation_sol(). Priment sur le territorial dans
        _static_params : classes de neige (conifères / feuillus / découvert), split
        fsa/fse/fsi, phénologie de l'ETR."""
        self._land_cover = lc

    def set_melt_params(self, mp: dict):
        """Params fonte RÉGIONAUX par nœud (degre_jour_modifie.csv du calage
        plateforme) : seuils par classe, taux par classe (mm/j/C), densité max,
        tassement, taux géothermique. Remplacent les init globales 12/14/16 et
        les seuils 0. Compatible spatial_melt (le NeRF module autour)."""
        for k, v in mp.items():
            self.register_buffer(f"melt_{k}", torch.as_tensor(v, dtype=torch.get_default_dtype()), persistent=False)
        self._melt_anchored = True

    def _etp(self, tmin_j, tmax_j, Rn, u2, ea):
        """ETP de Penman-Monteith, mm/j."""
        from meandre.vertical.evapotranspiration import ETModule
        return ETModule("penman").penman_monteith(tmin_j, tmax_j, Rn, u2, ea)

    def _pheno_tensors(self, classes, ref):
        """Cache les breakpoints phénologie (jbp/leaf/root) en tenseurs au device/
        dtype de ref, construits une seule fois. Évite numpy + alloc par pas."""
        # n_nodes dans la clé : en entraînement CONJOINT multi-régions, la même
        # colonne sert plusieurs régions — sans ça, la cache resservait les pct
        # de la région précédente (mismatch de tailles).
        # ref 0-d tolere (bancs qui passent des scalaires) : n_nodes vaut alors 1.
        key = (ref.device, ref.dtype, int(ref.shape[0]) if ref.dim() else 1)
        if getattr(self, "_pheno_cache_key", None) != key:
            T = lambda v: torch.as_tensor(v, dtype=ref.dtype, device=ref.device)
            self._pheno_cache = [(pct, T(jbp), T(leaf_bp), T(root_bp))
                                 for (pct, jbp, leaf_bp, root_bp) in classes]
            self._pheno_cache_key = key
        return self._pheno_cache

    def _profile_water_content(self, state: "HydrotelColumnState", pso: dict) -> Tensor:
        """Teneur en eau volumique du sol à chaque profondeur du profil de gel, (n_nodes, n_depth), lue sur l'état de la veille.

        Couche 1 sur [0, z1], puis les tranches du sol profond (column.deep_slices) ou les couches 2 et 3 ; sous le sol, la dernière
        couche. Sert à la chaleur latente du gel (column.frost_latent_heat, R700)."""
        prof = state.frost_profile
        n_depth = prof.shape[1]
        depth = torch.arange(n_depth, dtype=prof.dtype, device=prof.device)[None, :] * float(self.frost.dz)
        z1 = torch.as_tensor(pso["z1"], dtype=prof.dtype, device=prof.device).reshape(-1, 1).expand(prof.shape[0], 1)
        z2 = torch.as_tensor(pso["z2"], dtype=prof.dtype, device=prof.device).reshape(-1, 1).expand(prof.shape[0], 1)
        z3 = torch.as_tensor(pso["z3"], dtype=prof.dtype, device=prof.device).reshape(-1, 1).expand(prof.shape[0], 1)
        theta1 = state.theta1.to(prof.dtype)[:, None]
        if self.deep_soil is not None and state.slices is not None and state.slices.shape[1] == self.deep_slices:
            dzs = (z2 + z3) / self.deep_slices
            k = torch.clamp(torch.floor((depth - z1) / dzs), 0, self.deep_slices - 1).long()
            deep = torch.gather(state.slices.to(prof.dtype), 1, k)
        else:
            deep = torch.where(depth < z1 + z2, state.theta2.to(prof.dtype)[:, None], state.theta3.to(prof.dtype)[:, None])
        return torch.where(depth < z1, theta1.expand_as(deep), deep)

    def _frozen_shares(self, frost_profile: Tensor, frost_depth_cm: Tensor, pso: dict) -> dict:
        """Part gelée de la couche 1 et de chaque tranche du sol profond, posée dans les paramètres du sol (R700, 2026-12-01).

        INTERFACE POUR LE FREIN DE GEL DES TRANCHES (meandre/vertical/deep_slices.py). Clés ajoutées à une copie de pso :
        - « frozen_share_layer1 » (n_nodes,) : part gelée de l'eau de la couche 1, entre 0 et 1 ;
        - « frozen_share_slices » (n_nodes, N) : part gelée de l'eau de chaque tranche, de la plus haute à la plus basse ;
        - « frost_depth_m » (n_nodes,) : profondeur du nœud gelé le plus profond, en mètres (la profondeur de gel du module).
        La part est l'intégrale sur la couche de la part gelée de chaque profondeur, 1 − part liquide de sa température, la part
        liquide passant linéairement de 1 à 0 °C à 0 à −column.frost_latent_range_c (meandre.hydrotel.frost.frozen_share). Elle se
        lit sur la température de chaque profondeur : une tranche non gelée a une part nulle même sous une couche gelée, et une
        couche dégelée par le haut a une part nulle même si un nœud plus bas reste gelé. Elle ne dépend pas du manteau : l'isolation
        de la neige est déjà dans la température du sol."""
        from meandre.hydrotel.frost import frozen_share
        dz = float(self.frost.dz)
        dtype = frost_profile.dtype
        z1 = torch.as_tensor(pso["z1"], dtype=dtype, device=frost_profile.device).expand(frost_profile.shape[0])
        out = dict(pso)
        out["frost_depth_m"] = frost_depth_cm / 100.0
        out["frozen_share_layer1"] = frozen_share(frost_profile, dz, torch.zeros_like(z1), z1)
        if self.deep_soil is not None:
            z2 = torch.as_tensor(pso["z2"], dtype=dtype, device=frost_profile.device).expand_as(z1)
            z3 = torch.as_tensor(pso["z3"], dtype=dtype, device=frost_profile.device).expand_as(z1)
            dzs = (z2 + z3) / self.deep_slices
            i = torch.arange(self.deep_slices, dtype=dtype, device=frost_profile.device)[None, :]
            top = z1[:, None] + i * dzs[:, None]
            out["frozen_share_slices"] = frozen_share(frost_profile, dz, top, top + dzs[:, None])
        return out

    def _frozen_infiltration_gate(self, frost_depth_cm: Tensor, cover_mm: Tensor, theta1: Tensor, pso: dict) -> tuple[Tensor, Tensor, dict]:
        """Profondeur de gel et manteau passés à la porte de gel du sol à tranches, et paramètres du sol (column.frozen_infiltration, R700, 2026-12-01).

        F = part gelée de la couche 1 × θ1/θs1 est la part des pores de la couche 1 occupée par la glace ; la part gelée se lit sur la
        température de chaque profondeur (frozen_share), si bien que F s'annule dès que la couche 1 a dégelé par le haut.
        - « gate » : la profondeur du module et le manteau, inchangés (le clone).
        - « ice_impedance » : capacité d'infiltration et drainage de la couche 1 multipliés par 10^(−Ω F), Ω = column.ice_impedance_omega
          (Hansson et al. 2004 ; Swenson et al. 2012).
        - « impermeable_fraction » : une part f = (exp(−a (1 − F)) − exp(−a)) / (1 − exp(−a)) de la surface est imperméable, a =
          column.frozen_impermeable_shape (Niu et Yang 2006, repris par Noah-MP et CLM 4) ; l'apport qui y tombe ruisselle, et la capacité
          d'infiltration et le drainage de la couche 1 du reste valent (1 − f) fois ceux du sol dégelé. La part ruisselée s'ajoute à celle
          des aires saturées comme une union d'événements indépendants, 1 − (1 − part saturée) (1 − f), posée dans pso["saturated_fraction"].
        Le sol à tranches applique sa porte continue, ks1 (1 − profondeur / z1), et son seuil de neige ; la colonne lui passe donc la
        profondeur équivalente z1 × (1 − facteur) et un manteau nul, pour que la porte rende exactement le facteur, sans seuil de neige
        (l'isolation du manteau est dans la température du sol). La vraie profondeur et les parts gelées restent dans pso (frost_depth_m,
        frozen_share_layer1, frozen_share_slices)."""
        mode = settings.get("column.frozen_infiltration")
        if mode == "gate":
            return frost_depth_cm, cover_mm, pso
        if mode not in ("ice_impedance", "impermeable_fraction"):
            raise ValueError(f"column.frozen_infiltration inconnu : {mode!r} (attendu gate, ice_impedance ou impermeable_fraction)")
        if not getattr(self.deep_soil, "frozen_gate_continuous", False) or float(settings.get("column.frozen_gate_amplitude")) != 1.0:
            raise ValueError(f"column.frozen_infiltration = {mode!r} demande frozen_gate_continuous et column.frozen_gate_amplitude = 1")
        ths1 = torch.clamp(torch.as_tensor(pso["thetas1"], dtype=theta1.dtype, device=theta1.device), min=1e-6)
        se1 = torch.clamp(theta1 / ths1, 0.0, 1.0)
        ice = pso["frozen_share_layer1"] * se1
        z1 = torch.as_tensor(pso["z1"], dtype=theta1.dtype, device=theta1.device)
        if mode == "ice_impedance":
            factor = torch.pow(10.0, -float(settings.get("column.ice_impedance_omega")) * ice)
            return 100.0 * z1 * (1.0 - factor), torch.zeros_like(cover_mm), pso
        shape = float(settings.get("column.frozen_impermeable_shape"))
        impermeable = (torch.exp(-shape * (1.0 - ice)) - math.exp(-shape)) / (1.0 - math.exp(-shape))
        # Part saturée telle que le sol à tranches la calculerait (deep_slices.py, aire saturée), puis union avec la part gelée.
        out = dict(pso)
        if settings.get("column.slices_substep_runoff") and pso.get("saturated_fraction") is None:
            # Part gelee seule : le sol a tranches fait l'union avec la part saturee a chaque sous-pas.
            out["frozen_impermeable_share"] = impermeable
            return 100.0 * z1 * impermeable, torch.zeros_like(cover_mm), out
        if pso.get("saturated_fraction") is not None:
            saturated = torch.clamp(pso["saturated_fraction"], 0.0, 1.0)
        elif settings.get("column.saturated_area_exponent") is not None:
            if settings.get("column.saturated_area_exponent_from_field") and pso.get("vsa_exponent") is not None:
                saturated = torch.clamp(se1, min=1e-6) ** pso["vsa_exponent"]
            else:
                saturated = se1 ** float(settings.get("column.saturated_area_exponent"))
        else:
            saturated = torch.zeros_like(se1)
        out["saturated_fraction"] = 1.0 - (1.0 - saturated) * (1.0 - impermeable)
        return 100.0 * z1 * impermeable, torch.zeros_like(cover_mm), out

    def forward(self, P, tmin, tmax, Rn, u2, ea, doy, state: HydrotelColumnState,
                tmin_j=None, tmax_j=None, sw_in=None, rain=None, snow_part=None, canopy_available=None) -> tuple[Tensor, HydrotelColumnState, dict]:
        """Un pas de temps. P/tmin/tmax/Rn/u2/ea : forçage (n_nodes,). doy : jour
        julien (scalaire ou n_nodes). Retourne (prod_totale_mm, new_state, diag)."""
        assert self._static is not None, "appeler set_static() avant forward()"
        ps, pso, pe = self._static["snow"], self._static["soil"], self._static["etr"]
        _pg = self._static.get("frost_state") or {}
        tmin_j = tmin if tmin_j is None else tmin_j
        tmax_j = tmax if tmax_j is None else tmax_j
        doy_t = (doy.to(P.dtype) if torch.is_tensor(doy)
                 else torch.tensor(float(doy), dtype=P.dtype, device=P.device))

        # 1. split pluie/neige → fonte neige → apport
        if rain is None or snow_part is None:
            rain, snow_part = self._split_precip(P, tmin, tmax, ea=ea)
        _extra_melt = None
        if self.snow_learn_melt is not None:
            # Rayonnement net (MJ/m²/j), vent (m/s), pression de vapeur (kPa), tels que forward les reçoit.
            _extra_melt = self.snow_learn_melt(tmin, tmax, Rn, u2, ea)
        if self.snow_learn_probe is not None:
            _probe = self.snow_learn_probe(tmin, tmax, Rn, doy_t, state.snow.get("couvert_nival_mm", torch.zeros_like(tmin)))
            _extra_melt = _probe if _extra_melt is None else _extra_melt + _probe
        apport, snow_new = self.snow(tmin, tmax, rain, snow_part, doy_t, state.snow, ps, sw_in=sw_in, extra_melt_m=_extra_melt)

        # ── SUBLIMATION du manteau (opt-in, R32, 2026-08-22) ─────────────────
        # Kuzmin 1957, la parametrisation la plus simple de Raven (SUBLIM_KUZMIN) : elle
        # ne demande que u2 et e_a, deja dans le forcage. C'est une SORTIE D'EAU VERS
        # L'ATMOSPHERE : elle doit etre exposee au diagnostic (subl_mm), sinon l'audit
        # de fermeture (ETL_BILAN) lirait une fuite -- exactement le piege du milieu
        # humide (dette #12). La masse part de chaque classe au prorata du stock, et
        # hauteur/chaleur/eau retenue partent dans la meme proportion (la densite et la
        # temperature du manteau restant ne changent pas).
        subl_mm = None
        if getattr(self, "sublimation_mode", None) == "kuzmin":
            from meandre.hydrotel.snow import sublimation_kuzmin, DegreJourModifie as _DJM
            t_air = (tmin + tmax) / 2.0
            pot_m = sublimation_kuzmin(u2, ea, t_air) / 1000.0     # m/j potentiel
            subl_tot = torch.zeros_like(pot_m)
            for c in _DJM.CLASSES:
                st, ha, ch, er = snow_new[c]
                taken = torch.minimum(pot_m, st)                     # borne par le stock
                frac = torch.where(st > 0, (st - taken) / st.clamp(min=1e-12),
                                   torch.ones_like(st))
                snow_new[c] = (st - taken, ha * frac, ch * frac, er * frac)
                pct_c = ps["pct_" + c] if c != "decouver" else ps["pct_autres"]
                subl_tot = subl_tot + pct_c * taken
            snow_new["couvert_nival_mm"] = sum(
                (ps[f"pct_{c}"] if c != "decouver" else ps["pct_autres"]) * snow_new[c][0]
                for c in _DJM.CLASSES) * 1000.0
            subl_mm = subl_tot * 1000.0

        # hauteur agrégée du couvert nival [m] pour le gel
        high = sum(ps[f"pct_{c}" if c != "decouver" else "pct_autres"] * snow_new[c][1]
                   for c in DegreJourModifie.CLASSES)

        # 2. gel RANKINEN → profondeur de gel [cm]
        if self.use_frost:
            # PROPRIETES THERMIQUES DU CHAMP (2026-08-27). Elles n'existent pas sur un
            # ancien point de reprise : on retombe alors sur les scalaires du C++, ce
            # qui preserve la fidelite du clone.
            _wc = self._profile_water_content(state, pso) if settings.get("column.frost_latent_heat") else None
            frost_profile, frost_depth_cm = self.frost(
                tmin, tmax, high, state.frost_profile,
                pe["z11"], pe["z22"], pe["z33"],
                alpha=_pg.get("diff_gel"), fs=_pg.get("fs_neige"), water_content=_wc)
        else:
            frost_profile = state.frost_profile
            frost_depth_cm = torch.zeros_like(P)

        # 3. ETP × K_c (coefficient cultural NeRF par nœud) : donne au NeRF un levier
        # direct sur le volume (β).
        # K_c=1.0 par défaut si non fourni (chemins set_static hand-built).
        # K_c SAISONNIER (2026-09-28) : quand le modele porte le modulateur phenologique, il
        # pose chaque jour `_kc_dynamic`, K_c du champ module par les degres-jours cumules.
        # Motif : sur la Chateauguay le modele manque d'evapotranspiration l'ete et en a trop
        # a l'automne ; un coefficient constant dans l'annee ne peut corriger l'un sans
        # aggraver l'autre (registre, R202).
        _kc = getattr(self, "_kc_dynamic", None)
        _kc = _kc if _kc is not None else pe.get("K_c", 1.0)
        etp_ref = self._etp(tmin_j, tmax_j, Rn, u2, ea)
        etp = etp_ref * _kc
        # DEMANDE DE L'EAU LIBRE (2026-11-18). Le K_c du champ et la phenologie des feuillus multipliaient aussi
        # l'evaporation de l'eau libre, des milieux humides et des lacs : un lac evaporait 0,36 fois la demande
        # hors saison de feuilles. Sous `reference`, ces surfaces lisent l'ETP de Penman fois un coefficient declare.
        etp_water = etp_ref * float(settings.get("column.open_water_coefficient")) if settings.get("column.open_water_demand") == "reference" else None
        # COUVERT NIVAL DANS PENMAN (2026-10-02, opt-in MEANDRE_PENMAN_NEIGE=1). Le
        # rayonnement net du forcage suppose un albedo de 0,23 ; la Linacre d'Hydrotel
        # prenait l'albedo de la neige sous le manteau, Penman non. On rapporte la demande
        # au rayonnement absorbe, avec une fraction enneigee continue
        # f = 1 - exp(-SWE / 5 mm) : facteur 1 - f + f (1 - albedo_neige) / (1 - 0,23) ; échelle et albédo
        # déclarés (column.penman_snow_swe_scale_mm, column.penman_forcing_albedo).
        if settings.get("column.penman_snow"):
            _cover_values = snow_new.get("couvert_nival_mm", high * 1000.0)
            _albn = sum(ps[f"pct_{c}" if c != "decouver" else "pct_autres"]
                        * snow_new[f"albedo_{c}"] for c in DegreJourModifie.CLASSES)
            _fn = 1.0 - torch.exp(-torch.clamp(_cover_values, min=0.0) / float(settings.get("column.penman_snow_swe_scale_mm")))
            _snow_factor = 1.0 - _fn + _fn * torch.clamp(1.0 - _albn, min=0.0) / (1.0 - float(settings.get("column.penman_forcing_albedo")))
            etp = etp * _snow_factor
            if etp_water is not None:
                etp_water = etp_water * _snow_factor

        # 4. ETR par couche (sur theta DÉBUT de pas). Phénologie interpolée en
        # TORCH (breakpoints cachés en tenseurs) — plus de np.interp ni de synchro
        # float(doy) par pas de temps. Résultats identiques (interp linéaire clampé).
        pheno = getattr(self, "_pheno_cache", None)
        if pheno is None:   # chemin set_static construit a la main, hors entrainement
            pheno = self._pheno_tensors(pe["classes"], P)
        d = doy_t.reshape(-1)[0]                  # jour julien scalaire (tenseur, sans synchro)
        etp_classes, roots, leaves = [], [], []
        _cl_pheno = getattr(self, "phenology_classes", None) or settings.get("phenology.classes")
        if isinstance(_cl_pheno, str):
            _cl_pheno = _cl_pheno.split(",")
        _cl_pheno = set(_cl_pheno) if _cl_pheno else None
        _field_names = pe.get("class_names") or getattr(self, "_pheno_names", None) or [None] * len(pheno)
        # Phenologie sur le coefficient de culture (cible « kc ») : `etp` porte deja la forme
        # saisonniere pour toutes les classes. Les classes qui ne perdent pas leurs feuilles
        # reprennent la demande au K_c de base, sans la forme. Quand le sol ne limite pas
        # l'evapotranspiration, seule cette branche change le total : l'indice foliaire ne
        # fait que repartir entre evaporation du sol et transpiration (2026-09-29).
        _kc_base = pe.get("K_c", None)
        _shapeless = None
        if _cl_pheno is not None and getattr(self, "_kc_dynamic", None) is not None and _kc_base is not None:
            _shapeless = etp * (_kc_base / torch.clamp(self._kc_dynamic, min=1e-6))
        # Grandes cultures (phenology.crop_params, 2026-11-10) : leur propre forme saisonniere.
        _kc_crop = getattr(self, "_kc_dynamic_crop", None)
        _crop_classes = set(str(settings.get("phenology.crop_classes")).split(",")) if _kc_crop is not None else set()
        _crop_etp = (etp * (_kc_crop / torch.clamp(self._kc_dynamic, min=1e-6))
                     if _kc_crop is not None and getattr(self, "_kc_dynamic", None) is not None else None)
        for (pct, jbp_t, leaf_t, root_t), _field_name in zip(pheno, _field_names):
            _etp_cl = _shapeless if (_shapeless is not None and _field_name not in _cl_pheno) else etp
            if _crop_etp is not None and _field_name in _crop_classes:
                _etp_cl = _crop_etp
            etp_classes.append(_etp_cl * pct / 1000.0)
            roots.append(_interp1d(d, jbp_t, root_t).expand_as(P))
            leaves.append(_interp1d(d, jbp_t, leaf_t).expand_as(P))
        # Demande du troncon entier (mm) : somme des demandes de classe, deja ponderees par leur part et avant le retrait de l'interception,
        # plus la demande de l'eau libre sur sa fraction fse. `etp` (diagnostic « etp ») est la demande par unite de surface au K_c du jour ;
        # les classes sans phenologie (coniferes) evaporent au K_c de base et l'eau libre a la demande de reference : en hiver la somme
        # depasse etp (constat du 2026-12-01 au Saint-Laurent sud-ouest, ETR/ETP de 1,4 a 1,6 d'octobre a janvier).
        etp_reach = sum(etp_classes) * 1000.0 + pso["fse"] * (etp if etp_water is None else etp_water)
        if canopy_available is not None:
            # Toutes les demandes de classe sont déjà pondérées par leur superficie.
            # Répartir la demande résiduelle au prorata conserve la phénologie du sol.
            stored, cover = canopy_available
            soil_demand = sum(etp_classes).clamp_min(0.0) * 1000.0
            wet_leaf_demand = etp_ref * cover * float(settings.get("column.canopy_evaporation_coefficient"))
            canopy_evap = torch.minimum(stored, torch.minimum(wet_leaf_demand.clamp_min(0.0), soil_demand))
            residual = 1.0 - canopy_evap / soil_demand.clamp_min(1e-12)
            etp_classes = [demand * residual for demand in etp_classes]
        # PRELEVEMENT RACINAIRE PAR LA ZONE RACINAIRE (column.root_uptake = root_zone, 2026-12-01, audit physique, defaut n° 4). Sous le sol a
        # tranches, le stress de la couche 3 etait lu sur sa teneur moyenne jusqu'au roc, donc sur la nappe, et l'eau prise a la couche 3 etait
        # repartie jusqu'au roc : la vegetation ne manquait jamais d'eau. Ici le stress est juge et l'eau prise tranche par tranche, sur la seule
        # zone racinaire, avec la succion de la loi des tranches.
        _etr_slices_rz = None
        _sl_pre = None
        if settings.get("column.root_uptake") == "root_zone":
            if self.deep_soil is None:
                raise ValueError("column.root_uptake = 'root_zone' demande column.deep_slices > 0")
            if pe.get("matric") is None:
                raise ValueError("column.root_uptake = 'root_zone' demande column.water_stress = 'matric'")
            from meandre.hydrotel.et import log_suction_vg, root_zone_uptake
            from meandre.vertical.deep_slices import SliceLaw, overlap_weights
            _sl_pre = self._reconciled_slices(state, pso)
            _mat = pe["matric"]
            _law = SliceLaw(settings.get("column.slice_retention"), pso["thetas3"], pso["theta_r3"], pso["vg_alpha3"], pso["vg_n3"], pso["ks3"], settings.get("column.slice_air_entry_m"), settings.get("column.slice_specific_storage_per_m"))
            _psi_sl = _law.psi(_sl_pre)
            _log_psi = torch.cat([log_suction_vg(state.theta1, *_mat["layers"][0])[:, None], torch.log(torch.clamp(_psi_sl, min=torch.finfo(_psi_sl.dtype).tiny))], dim=1)
            _tops, _bottoms = compartment_bounds(pso["z1"], pso["z2"], pso["z3"], self.deep_slices)
            _etr_c = root_zone_uptake(_log_psi, _tops, _bottoms, etp_classes, roots, leaves, pe["des"], pe["coef_assech"], _mat["psi50"], _mat["shape"], _mat["compensation"], float(settings.get("column.root_distribution_beta")), capped_by_demand=bool(settings.get("column.etr_capped_by_demand")))
            e1, _etr_slices_rz = _etr_c[:, 0], _etr_c[:, 1:]
            _rw2, _rw3, _rdz = overlap_weights(pso["z2"], pso["z3"], self.deep_slices)
            e2 = (_etr_slices_rz * _rw2 / _rdz[:, None]).sum(1)
            e3 = _etr_slices_rz.sum(1) - e2
        else:
            e1, e2, e3 = calcule_etr(state.theta1, state.theta2, state.theta3,
                                     etp_classes, roots, leaves, pe["thetacc"], pe["thetapf"],
                                     pe["alpha"], pe["z11"], pe["z22"], pe["z33"], pe["des"], pe["coef_assech"],
                                     layered=pe.get("layered"), matric=pe.get("matric"), capped_by_demand=bool(settings.get("column.etr_capped_by_demand")))

        # 5. bilan sol BV3C2 (porte gel via prof_gel_cm + couvert nival)
        cover_mm = snow_new["couvert_nival_mm"]
        # TRANSPIRATION FREINEE PAR LE SOL FROID (2026-10-02, opt-in MEANDRE_TRANSP_TSOL_REF en
        # degres). Les racines prelevent mal dans un sol gele ou froid : la colonne laissait
        # pourtant l'ETR de chaque couche ne dependre que de son humidite, d'ou une ET de
        # printemps au-dessus de MOD16 (+0,5 a 0,7 mm/j en mai-juillet sur le bassin a lacs).
        # Facteur continu par couche, f = 1 - exp(-softplus(T) / T_ref), T moyenne du profil
        # de Rankinen sur la couche : nul sous zero, proche de 1 quand le sol est chaud.
        _tref = settings.get("column.transpiration_soil_temp_ref")
        if _tref is not None and self.use_frost and frost_profile is not None and frost_profile.dim() == 2:
            _nd = frost_profile.shape[1]
            _dz = float(getattr(self.frost, "dz", 0.05))
            _prof = torch.arange(_nd, device=frost_profile.device, dtype=frost_profile.dtype) * _dz
            _z1 = torch.as_tensor(pe["z11"], device=frost_profile.device, dtype=frost_profile.dtype)
            _z2 = _z1 + torch.as_tensor(pe["z22"], device=frost_profile.device, dtype=frost_profile.dtype)
            _z3 = _z2 + torch.as_tensor(pe["z33"], device=frost_profile.device, dtype=frost_profile.dtype)
            _bounds = [(torch.zeros_like(_z1), _z1), (_z1, _z2), (_z2, _z3)]
            _fact = []
            for _high, _bas in _bounds:
                _m = ((_prof[None, :] >= _high.reshape(-1, 1)) & (_prof[None, :] < _bas.reshape(-1, 1))).to(frost_profile.dtype)
                _m = _m.expand_as(frost_profile)
                _tk = (frost_profile * _m).sum(dim=1) / _m.sum(dim=1).clamp(min=1.0)
                _tk = torch.where(_m.sum(dim=1) > 0, _tk, frost_profile[:, -1])
                _fact.append(1.0 - torch.exp(-torch.nn.functional.softplus(_tk) / float(_tref)))
            e1, e2, e3 = e1 * _fact[0], e2 * _fact[1], e3 * _fact[2]
            if _etr_slices_rz is not None:
                # Facteur de chaque tranche : moyenne de ceux des anciennes couches 2 et 3, ponderee par l'epaisseur recouverte.
                _etr_slices_rz = _etr_slices_rz * (_rw2 * _fact[1][:, None] + _rw3 * _fact[2][:, None]) / _rdz[:, None]
                e2 = (_etr_slices_rz * _rw2 / _rdz[:, None]).sum(1)
                e3 = _etr_slices_rz.sum(1) - e2
        # ETR RAPPORTEE A LA SURFACE DE SOL (2026-10-02). Les classes d'ETR sont ponderees par
        # leur part du TRONCON, dont la somme vaut fsa : e1..e3 sont donc des lames du tronçon.
        # Le sol les retirait comme des lames par unite de surface de SOL, puis sa production
        # etait multipliee par fsa : le tronçon n'evaporait que fsa fois l'ETR calculee, et le
        # reste ressortait en debit (audit : -3,6 % de la precipitation en Outaouais sol libre,
        # croissant avec l'eau libre et l'impermeable). Masque sous le calage d'Hydrotel, qui
        # pose fsa = 1. On retire du sol e / fsa, pour que le tronçon perde exactement e.
        _fsa = torch.clamp(pso["fsa"], min=SOIL_FRACTION_FLOOR)
        e1_soil, e2_soil, e3_soil = e1 / _fsa, e2 / _fsa, e3 / _fsa
        # VISCOSITE DE L'EAU (2026-10-16, R384, opt-in MEANDRE_VISCOSITE_TREF en degres). La
        # conductivite hydraulique varie comme l'inverse de la viscosite de l'eau, qui double
        # presque de 20 a 2 degres (Vogel). Le sol drainait l'hiver au rythme de l'automne et
        # rechargeait la nappe tout l'hiver (R383). Facteur par couche mu(T_ref)/mu(T), T moyenne
        # du profil de Rankinen sur la couche, bornee a 0 degre (le gel est traite a part).
        _vref = settings.get("column.viscosity_tref")
        if _vref is not None and self.use_frost and frost_profile is not None and frost_profile.dim() == 2:
            _nd = frost_profile.shape[1]
            _dz = float(getattr(self.frost, "dz", 0.05))
            _prof = torch.arange(_nd, device=frost_profile.device, dtype=frost_profile.dtype) * _dz
            _za = torch.as_tensor(pe["z11"], device=frost_profile.device, dtype=frost_profile.dtype)
            _zb = _za + torch.as_tensor(pe["z22"], device=frost_profile.device, dtype=frost_profile.dtype)
            _zc = _zb + torch.as_tensor(pe["z33"], device=frost_profile.device, dtype=frost_profile.dtype)

            def _mu(t):
                return 2.414e-5 * torch.pow(10.0, 247.8 / (t + 133.15))

            _visc = []
            for _high, _bas in ((torch.zeros_like(_za), _za), (_za, _zb), (_zb, _zc)):
                _m = ((_prof[None, :] >= _high.reshape(-1, 1)) & (_prof[None, :] < _bas.reshape(-1, 1))).to(frost_profile.dtype)
                _m = _m.expand_as(frost_profile)
                _tk = (frost_profile * _m).sum(dim=1) / _m.sum(dim=1).clamp(min=1.0)
                _tk = torch.where(_m.sum(dim=1) > 0, _tk, frost_profile[:, -1])
                _visc.append(_mu(torch.tensor(float(_vref), dtype=_tk.dtype, device=_tk.device)) / _mu(torch.clamp(_tk, min=0.0)))
            pso = dict(pso)
            pso["ks1"], pso["ks2"], pso["ks3"] = pso["ks1"] * _visc[0], pso["ks2"] * _visc[1], pso["ks3"] * _visc[2]
            pso["visc2"], pso["visc3"] = _visc[1], _visc[2]
        # Stock de nappe de la veille en m, lu par les formes d'aire saturee du profil
        # declare (SPILL_GW) ; pose a chaque pas, jamais en static.
        if getattr(self, "_day_s_gw", None) is not None:
            pso = dict(pso)
            pso["s_gw"] = self._day_s_gw / 1000.0
        if getattr(self, "_saturation_index", None) is not None:
            from meandre.vertical.saturated_area import saturated_fraction
            _lam, _logf, _length = self._saturation_index
            _wt = self._water_table
            _sy = torch.full_like(self._day_s_gw, _wt["sy"]) if getattr(self, "_rock_porosity", None) is None else self._rock_porosity.to(self._day_s_gw.dtype)
            pso = dict(pso)
            pso["saturated_fraction"] = saturated_fraction(self._day_s_gw / (1000.0 * _sy), _length.to(self._day_s_gw.dtype), _lam, _logf)
        # Facteur de gradient du drainage profond, calcule chaque jour sur la nappe de la veille. Il n'etait lu
        # que par les parametres statiques, batis une fois par simulation avant le premier jour : le couplage
        # nappe-colonne n'agissait jamais (2026-11-19).
        if getattr(self, "_l3_gradient", None) is not None:
            pso = dict(pso)
            pso["l3_gradient"] = self._l3_gradient
        if getattr(self, "_water_table_distance", None) is not None:
            pso = dict(pso)
            pso["water_table_distance_m"] = self._water_table_distance
        if self.gradient_trace is not None:
            self.gradient_trace.capture_soil(doy_t, dict(theta1=state.theta1, theta2=state.theta2, theta3=state.theta3, apport=apport, etp=etp, frost_depth_cm=frost_depth_cm, cover_mm=cover_mm, etr1_mm=e1_soil * 1000.0, etr2_mm=e2_soil * 1000.0, etr3_mm=e3_soil * 1000.0, etp_water_mm=etp_water), pso)
        slices_new = None
        if self.deep_soil is not None:
            from meandre.vertical.deep_slices import layers_from_slices, overlap_weights, slices_from_layers
            _z2, _z3 = pso["z2"], pso["z3"]
            _w2, _w3, _dz = overlap_weights(_z2, _z3, self.deep_slices)
            _sl = self._reconciled_slices(state, pso) if _sl_pre is None else _sl_pre
            if _etr_slices_rz is not None:
                # Prelevement racinaire de chaque tranche (column.root_uptake = root_zone), rapporte a la surface de sol comme e1..e3.
                _etr_sl = _etr_slices_rz * 1000.0 / _fsa[:, None]
            else:
                # ETR des anciennes couches 2 et 3, repartie sur les tranches au prorata de l'epaisseur recouverte.
                _etr_sl = (e2_soil * 1000.0)[:, None] * _w2 / _z2[:, None] + (e3_soil * 1000.0)[:, None] * _w3 / _z3[:, None]
            _gate_depth_cm, _gate_cover_mm = frost_depth_cm, cover_mm
            if self.use_frost and frost_profile is not None and frost_profile.dim() == 2:
                pso = self._frozen_shares(frost_profile, frost_depth_cm, pso)
                _gate_depth_cm, _gate_cover_mm, pso = self._frozen_infiltration_gate(frost_depth_cm, cover_mm, state.theta1, pso)
            ps_surf, ph, pb, rech, t1, slices_new, sdiag = self.deep_soil(
                state.theta1, _sl, apport, etp, _gate_depth_cm, _gate_cover_mm, pso, etr1_mm=e1_soil * 1000.0, etr_slices_mm=_etr_sl, etp_water_mm=etp_water)
            t2, t3 = layers_from_slices(slices_new, _z2, _z3)
        else:
            ps_surf, ph, pb, rech, (t1, t2, t3), sdiag = self.soil(
                state.theta1, state.theta2, state.theta3, apport, etp, frost_depth_cm, cover_mm, pso,
                etr1_mm=e1_soil * 1000.0, etr2_mm=e2_soil * 1000.0, etr3_mm=e3_soil * 1000.0, etp_water_mm=etp_water)
        prod = ps_surf + ph + pb   # mm

        # 5b. Hydrogramme de VERSANT (cascade de Nash, fidèle Hydrotel, porté de
        # column.py). Lisse les composantes RAPIDES par étalement des temps de
        # parcours de versant AVANT le canal : surface POINTUE (k court, pic
        # préservé) + interflow LARGE (k long), baseflow direct. À coupler avec
        # pure_advection (canal cinématique). Sans lui, le Muskingum diffusif lisse
        # au mauvais endroit (pansement, cf 2026-06-27). forward sans le flag =
        # inchangé (fidélité 370.9 préservée).
        uh1n = uh2n = uh3n = uh4n = None
        prod_fast = ps_surf   # ruissellement de surface livre au troncon, seule part etalee par le noyau de versant sous routing.hillslope_kernel_scope = surface
        if self.use_hillslope_uh:
            def _nash(inflow, s1, s2, log_k):
                if s1 is None: s1 = torch.zeros_like(inflow)
                if s2 is None: s2 = torch.zeros_like(inflow)
                k = torch.nn.functional.softplus(log_k) + 0.05      # jours
                a = 1.0 - torch.exp(-1.0 / k)                       # relâché/jour
                s1n = s1 + inflow; o1 = s1n * a; s1_new = s1n - o1
                s2n = s2 + o1;     o2 = s2n * a; s2_new = s2n - o2
                return o2, s1_new, s2_new
            surf_out, uh1n, uh2n = _nash(ps_surf, state.uh_s1, state.uh_s2, self.log_uh_k_surf)
            inter_out, uh3n, uh4n = _nash(ph, state.uh_s3, state.uh_s4, self.log_uh_k_inter)
            prod = surf_out + inter_out + pb
            prod_fast = surf_out

        # 6. milieu humide isolé (optionnel). production_surf/hypo/base.csv d'Hydrotel
        # est POST-MH (bv3c2.cpp l.838-895) : la prod totale passe dans le réservoir
        # SWAT puis prod = prodOld·(1−wetdrafr) + wetprod. Vectorisé sur tous les nœuds,
        # masqué (wmask) pour que les nœuds sans MH soient un no-op EXACT.
        wet_vol = state.wet_vol
        _etr_mh = _wvol_mm = _seep_mm = None
        if self._static["wetland"] is not None:
            w = self._static["wetland"]
            apport_w = apport * w["wet_fr_area"]   # apport × fraction superficie wetland
            # clamp wet_vol>0 : évite 0^A=NaN dans le gradient (volume physique, pas
            # de masquage ; les vrais nœuds MH ont wet_vol>0, ce plancher est négligeable)
            vol_in = torch.clamp(state.wet_vol, min=1e-9)
            # Demande du reservoir : celle de l'eau libre, et sous `column.wetland_evaporation_capped_by_demand` au plus
            # ce que le sol de la meme surface n'a pas deja evapore (2026-11-18 : les deux s'additionnaient).
            _wet_demand = etp if etp_water is None else etp_water
            if settings.get("column.wetland_evaporation_capped_by_demand"):
                _wet_demand = capped_wetland_demand(_wet_demand, (e1_soil + e2_soil + e3_soil) * 1000.0, w["c_ev"])
            # INFILTRATION DU FOND VERS LE SOL (wetland.seepage_destination = soil, audit du 2026-12-01) : l'eau infiltree par le fond du
            # milieu humide entre dans le compartiment sous lui, premiere tranche du sol profond ou couche 2, au lieu de rejoindre le
            # troncon le jour meme ; elle est plafonnee par l'espace poreux libre de ce compartiment (m3 sur l'aire du troncon).
            _seep_soil = settings.get("wetland.seepage_destination") == "soil"
            _seep_cap = None
            if _seep_soil:
                _area_soil = w["hru_ha"] * 1.0e4 * torch.clamp(pso["fsa"], min=SOIL_FRACTION_FLOOR)
                if slices_new is not None:
                    _seep_cap = torch.clamp(pso["thetas3"] - slices_new[:, 0], min=0.0) * _dz * _area_soil
                else:
                    _seep_cap = torch.clamp(pso["thetas2"] - t2, min=0.0) * pso["z2"] * _area_soil
            wet_vol_n, wsep, wflwi, wflwo, wprod, wev = calcul_milieu_humide_isole(
                vol_in, apport_w, _wet_demand, prod, w["hru_ha"], w["wet_dra_fr"],
                w["A"], w["B"], w["wetnvol"], w["wetmxvol"], w["wet_k"], w["c_ev"], w["c_prod"], seepage_capacity_m3=_seep_cap)
            if _seep_soil:
                _seep_theta = torch.where(w["wmask"], wsep, torch.zeros_like(wsep)) / _area_soil
                if slices_new is not None:
                    slices_new = torch.cat([slices_new[:, :1] + (_seep_theta / _dz)[:, None], slices_new[:, 1:]], dim=1)
                    t2, t3 = layers_from_slices(slices_new, _z2, _z3)
                else:
                    t2 = t2 + _seep_theta / pso["z2"]
                _seep_mm = torch.where(w["wmask"], wsep / torch.clamp(w["hru_ha"] * 10.0, min=1e-9), torch.zeros_like(prod))
            prod_w = prod * (1.0 - w["wet_dra_fr"]) + wprod
            prod = torch.where(w["wmask"], prod_w, prod)
            prod_fast = torch.where(w["wmask"], prod_fast * (1.0 - w["wet_dra_fr"]), prod_fast)
            wet_vol = torch.where(w["wmask"], wet_vol_n, state.wet_vol)
            # DEUX TERMES qui manquaient au diagnostic (2026-08-20). L'evaporation du
            # milieu humide est une perte atmospherique reelle, jamais declaree ; et le
            # volume du reservoir est un STOCK, jamais expose. Sans eux, un audit de
            # fermeture lit une fuite de 1.97 % de la precipitation, correlee a 0.48
            # avec la fraction de milieux humides. La physique ne change pas : on
            # publie ce qui existait deja.
            _ha10 = torch.clamp(w["hru_ha"] * 10.0, min=1e-9)
            _etr_mh = torch.where(w["wmask"], wev / _ha10, torch.zeros_like(prod))
            _wvol_mm = torch.where(w["wmask"], wet_vol / _ha10, torch.zeros_like(prod))

        new_state = HydrotelColumnState(t1, t2, t3, snow_new, frost_profile, wet_vol,
                                        uh1n, uh2n, uh3n, uh4n, slices_new)
        # ET du TRONÇON : sol (e1..e3, deja rapportees au tronçon) plus evaporation de l'eau
        # libre, perte atmospherique que le bilan doit voir (2026-10-02).
        etr_tot = (e1 + e2 + e3) * 1000.0 + sdiag.get("evap_eau_mm", 0.0)
        diag = dict(apport=apport, etp=etp, **({} if etp_water is None else {"etp_eau": etp_water}), etr1=e1 * 1000.0, etr2=e2 * 1000.0, etr3=e3 * 1000.0,
                    frost_depth_cm=frost_depth_cm, couvert_nival_mm=cover_mm,
                    prod_surf=ps_surf, prod_hypo=ph, prod_base=pb, prod_fast=prod_fast,
                    # clés attendues par model.py / SimDiagnostics
                    etr=etr_tot, etp_reach=etp_reach, snowmelt=apport, lateral_mm=prod,
                    untreated_time=sdiag["temps_non_traite"])
        # milieu humide : evaporation et STOCK, exposes le 2026-08-20 (ils existaient
        # dans la physique mais n'etaient rendus par aucune sortie, ce qui rendait le
        # bilan d'eau infermable)
        # pluie nette sur l'eau libre, partie du ruissellement de surface (2026-10-04)
        if canopy_available is not None:
            diag["etr_canopy"] = canopy_evap
            diag["etr"] = diag["etr"] + canopy_evap
        if "ruiss_eau_mm" in sdiag:
            diag["ruiss_eau_mm"] = sdiag["ruiss_eau_mm"]
        if "ruiss_declare_mm" in sdiag:
            diag["ruiss_declare_mm"] = sdiag["ruiss_declare_mm"]
        if "layer3_lateral" in sdiag:
            diag["layer3_lateral"] = sdiag["layer3_lateral"]
        if _etr_mh is not None:
            diag["etr_mh_mm"] = _etr_mh
            diag["wet_vol_mm"] = _wvol_mm
        if _seep_mm is not None:
            diag["wetland_seepage_to_soil_mm"] = _seep_mm
        if subl_mm is not None:
            # sortie atmospherique : indispensable a la fermeture du bilan (ETL_BILAN)
            diag["subl_mm"] = subl_mm
        if self.gradient_trace is not None:
            self.gradient_trace.observe(doy_t, dict(apport=apport, hauteur_neige=high, couvert_nival_mm=cover_mm, profondeur_gel_cm=frost_depth_cm, etp=etp, etr1=e1, etr2=e2, etr3=e3, prod_surf=ps_surf, prod_hypo=ph, prod_base=pb, recharge=rech, theta1=t1, theta2=t2, theta3=t3, prod=prod, theta1_veille=state.theta1, theta2_veille=state.theta2, theta3_veille=state.theta3))
        return prod, new_state, diag


# ── Cycles annuels par défaut (physio/ind_fol.def, pro_rac.def DELISLE) ──
_JBP = [1, 100, 135, 166, 180, 210, 244, 270, 274, 280, 365]
_LEAF = {"feuillus": [3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 3], "ouverts": [1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 1],
         "humides": [2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 2], "conifers": [5] * 11,
         "mixtes": [3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 3], "agri": [0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0],
         # végétation générique boréal QC (défaut quand l'occupation manque) :
         # LAI saisonnier modéré, racine ~1.2 m (cf pro_rac.def SLSO forêt = 1.26)
         "default": [2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 2]}
_ROOT = {"feuillus": [1.5] * 11, "ouverts": [0.5] * 11, "humides": [0.75] * 11,
         "conifers": [1.0] * 11, "mixtes": [1.25] * 11,
         "agri": [0, 0, 0.3, 0.55, 0.7, 0.8, 0.8, 0.8, 0.3, 0, 0],
         "default": [1.2] * 11}


def build_static_params(n_nodes, lat, slope, orientation, texture, z, land_cover_table,
                        device="cpu", dtype=torch.float64):
    """Construit les 3 dicts de params statiques par nœud à partir de descripteurs
    simples. SEAM Phase A : le NeRF/territorial fournira le sous-ensemble apprenable
    (texture/profondeurs/occupation régionalisés) à la place de ces scalaires.

    occupation : dict {classe: pourcentage} pour conifers/feuillus/mixtes/agri/
        urbain/routes/ouverts/eau/sols_nus/humides. eau→fse, urbain+routes→fsi,
        reste→fsa. Les classes ET = perméables non nulles (hors eau/imperm).
    texture : nom dans SOIL_TEXTURES. z = (z1,z2,z3) épaisseurs [m]."""
    T = lambda v: torch.full((n_nodes,), float(v), device=device, dtype=dtype)
    ce1, ce0 = init_ce(T(lat), T(slope), T(orientation))
    occ = {k: land_cover_table.get(k, 0.0) for k in
           ("conifers", "feuillus", "mixtes", "agri", "urbain", "routes", "ouverts", "eau", "sols_nus", "humides")}
    pct_conifer = occ["conifers"]
    pct_deciduous = occ["feuillus"] + occ["mixtes"]   # CLASSE INTEGRE FEUILLUS = feuillus + mixtes (DELISLE)
    p_snow = dict(lat=T(lat), ce1=ce1, ce0=ce0,
                  pct_conifers=T(pct_conifer), pct_feuillus=T(pct_deciduous),
                  pct_autres=T(max(1.0 - pct_conifer - pct_deciduous, 0.0)),
                  coeff_fonte_conifers=T(.012), coeff_fonte_feuillus=T(.014), coeff_fonte_decouver=T(.016),
                  seuil_fonte_conifers=T(0.0), seuil_fonte_feuillus=T(0.0), seuil_fonte_decouver=T(0.0),
                  taux_fonte_geo=T(settings.get("snow.ground_melt_mm_per_day")), densite_max=T(466.0), constante_tassement=T(0.1))

    fse = occ["eau"]
    fsi = occ["urbain"] + occ["routes"]
    fsa = max(1.0 - fse - fsi, 0.0)
    p_soil = make_params(texture, texture, texture, slope=slope, fsa=fsa, fse=fse, fsi=fsi,
                         krec=1e-6, cin=0.3, coef_recharge=0.0, device=device)
    for i in (1, 2, 3):
        p_soil[f"z{i}"] = T(z[i - 1])

    tx = SOIL_TEXTURES[texture]
    et_classes = []
    field_names = []
    for c in ("conifers", "feuillus", "mixtes", "agri", "ouverts", "sols_nus", "humides"):
        pct = occ.get(c if c != "feuillus" else "feuillus", 0.0)
        if c in _LEAF and pct > 0:
            et_classes.append((pct, _JBP, _LEAF[c], _ROOT[c]))
            field_names.append(c)
    p_etr = dict(thetacc=T(tx["thetacc"]), thetapf=T(tx["thetapf"]), alpha=T(_TEXTURE_ALPHA[texture]),
                 des=T(0.6), coef_assech=T(1.0), z11=z[0], z22=z[1], z33=z[2], classes=et_classes, class_names=field_names, K_c=T(1.0))
    return p_snow, p_soil, p_etr


# alpha (assèchement ETR) par texture, proprietehydrolique.sol
_TEXTURE_ALPHA = {"sand": 10.0, "loamy_sand": 6.0, "sandy_loam": 4.5, "loam": 3.5,
                  "silt_loam": 3.0, "clay": 0.5, "peat": 6.0}
