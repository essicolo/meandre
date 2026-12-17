"""Top-level HydroModel model class.

Orchestrates: spatial encoder -> vertical column -> routing -> loss.

The simulate() method runs one full forward pass over n_timesteps days.
"""

from __future__ import annotations

from pathlib import Path

import dataclasses
import os

import torch
import torch.nn as nn
from torch import Tensor

from meandre.routing.dam import DamData
from meandre.utils import settings
from meandre.routing.graph import RiverGraph
from meandre.routing.message_passing import RoutingLayer
from meandre.routing.temperature import StreamTemperatureModule
from meandre.routing.withdrawals import WithdrawalData
from meandre.spatial.field_network import SpatialFieldNetwork, SpatialParams
from meandre.spatial.territorial import TerritorialFeatures
from meandre.utils.diagnostics import SimDiagnostics
from meandre.utils.state import HydroState
# VerticalColumn (colonne native legacy) importée paresseusement dans __init__
# uniquement quand column_mode != "hydrotel" (découplage du clone Hydrotel).


# Clés d'init RETIRÉES du code mais présentes dans les points de reprise déjà
# écrits : les filtrer au rejeu, sinon tout checkpoint antérieur devient illisible.
#   compile_column (retiré le 2026-08-19) : compilait tout le pas de la colonne ; la
#   compilation échouait et retombait en eager en silence, pour 1,5x plus lent que
#   l'eager franc (banc OUTV : 240,7 contre 157,5 min/époque).
#   Retirées le 2026-10-23 avec les branches anciennes qu'aucun modèle en service n'emploie :
#   l'encodeur temporel GRU et son Concrete Dropout (use_temporal, context_window,
#   concrete_dropout, concrete_init_p), le correcteur résiduel d'état (use_residual,
#   residual_history, n_state_vars, clamp_min, clamp_max), le bruit d'état AR(1)
#   (use_state_noise), l'attention de temps de transfert et son tampon des débits sortants
#   (use_travel_time_attn, max_travel_time), la tête de mélange (use_mixture_head,
#   mixture_n_components, mixture_hidden) et la tête de quantiles contextuelle
#   (use_contextual_quantile_head, cqh_n_features, cqh_taus, cqh_hidden). Les têtes de
#   bruit sigma n'avaient pas de clé d'init ; les poids noise_head* des anciens points de
#   reprise sont ignorés au chargement (strict=False).
OBSOLETE_INIT_KEYS = (
    "compile_column",
    "use_temporal",
    "context_window",
    "concrete_dropout",
    "concrete_init_p",
    "use_residual",
    "residual_history",
    "n_state_vars",
    "clamp_min",
    "clamp_max",
    "use_state_noise",
    "use_travel_time_attn",
    "max_travel_time",
    "use_mixture_head",
    "mixture_n_components",
    "mixture_hidden",
    "use_contextual_quantile_head",
    "cqh_n_features",
    "cqh_taus",
    "cqh_hidden",
    # Retirées le 2026-11-05 : seule l'ETP de Penman reste, le ruissellement hortonien est réfuté.
    "et_mode",
    "use_hortonian",
    "horton_precomputed",
)


def drop_obsolete_init_kwargs(kw: dict) -> dict:
    """Copie de kw sans les clés d'init supprimées du code."""
    return {k: v for k, v in kw.items() if k not in OBSOLETE_INIT_KEYS}


def reset_routing_modulation(sd: dict, recorded: dict | None) -> bool:
    """Remet au centre la sortie `K_musk_hours` d'un point de reprise entraine sous Muskingum et repris sous
    `routing.scheme = "travel_time"` (en place) ; rend vrai si la ligne a ete remise a zero.

    Sous Muskingum la sortie brute se lit entre deux bornes en heures ; sous travel_time elle module le temps de
    parcours longueur / celerite d'un facteur exp(±1,5). Reprise telle quelle, la sortie du modele fige donnait une
    celerite de 0,2 a 2,2 fois la celerite declaree selon le troncon (2026-11-19, R600). `recorded` est la recette
    ecrite dans le point de reprise ; sans elle, le point de reprise est tenu pour entraine sous Muskingum."""
    if settings.get("routing.scheme") != "travel_time":
        return False
    if ((recorded or {}).get("settings") or {}).get("routing.scheme") == "travel_time":
        return False
    row = [f.name for f in dataclasses.fields(SpatialParams)].index("K_musk_hours")
    done = False
    for key in ("spatial_encoder.fc_out.weight", "spatial_encoder.fc_out.bias", "spatial_encoder.static_params"):
        if key in sd and sd[key].shape[0] > row:
            sd[key] = sd[key].clone()
            sd[key][row] = 0.0
            done = True
    return done


def lake_share_at(node_coords, path):
    """Part mesuree de la production locale qui traverse un plan d'eau hors reseau, par noeud, lue dans le parquet `path` (colonnes lon, lat, lake_drained_fraction) et appariee aux coordonnees arrondies a 1e-4 degre ; un noeud absent (lac route) prend 0."""
    import os
    import numpy as np
    import pandas as pd
    path = os.path.expandvars(str(path).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    t = pd.read_parquet(path, columns=["lon", "lat", "lake_drained_fraction"])
    keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
    table = dict(zip(keys, t["lake_drained_fraction"].tolist()))
    c = node_coords.detach().cpu().double().numpy()
    return torch.tensor([table.get(k, 0.0) for k in (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist()], dtype=torch.float32)

def river_depth_at(node_coords, path, default):
    """Profondeur du lit sous la surface (m) par noeud, lue dans le parquet `path` (colonnes lon, lat, river_depth_m) et appariee aux coordonnees arrondies a 1e-4 degre ; un noeud absent (lac route, tronçon sans cellule) prend `default` (groundwater.river_depth_m)."""
    import os
    import numpy as np
    import pandas as pd
    path = os.path.expandvars(str(path).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    t = pd.read_parquet(path, columns=["lon", "lat", "river_depth_m"])
    keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
    table = dict(zip(keys, t["river_depth_m"].tolist()))
    c = node_coords.detach().cpu().double().numpy()
    values = [table.get(k) for k in (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist()]
    known = sum(v is not None for v in values)
    return torch.tensor([float(default) if v is None else float(v) for v in values], dtype=torch.float32), known

def remap_field_outputs(sd: dict, stored_names, encoder) -> None:
    """Reprend, par leur NOM, les sorties du champ spatial d'un point de reprise (en place).

    `stored_names` est la liste des sorties ecrite par `save` ; absente, le point de reprise est
    anterieur au 2026-11-07 et porte un prefixe de LEGACY_FIELD_ORDER, de la longueur de fc_out.
    Sont reprises les lignes de fc_out (ou de static_params), les colonnes des codes latents
    additifs et celles de l'entree de la tete de quantiles. Une sortie retiree depuis est ecartee,
    une sortie nouvelle est mise a zero, et les deux sont nommees.
    """
    from meandre.spatial.field_network import LEGACY_FIELD_ORDER
    new_names = [f.name for f in dataclasses.fields(SpatialParams)]
    p = "spatial_encoder."
    if p + "fc_out.weight" in sd:
        old_n = int(sd[p + "fc_out.weight"].shape[0])
    elif p + "static_params" in sd:
        old_n = int(sd[p + "static_params"].shape[0])
    else:
        return
    if stored_names is None:
        if old_n > len(LEGACY_FIELD_ORDER):
            raise ValueError(f"point de reprise illisible : le champ spatial y porte {old_n} sorties, plus que les {len(LEGACY_FIELD_ORDER)} de l'ancien ordre, sans la liste de leurs noms (spatial_field_names)")
        old_names = list(LEGACY_FIELD_ORDER[:old_n])
    else:
        old_names = list(stored_names)
        if len(old_names) != old_n:
            raise ValueError(f"point de reprise incoherent : {len(old_names)} noms de sorties du champ pour {old_n} lignes de fc_out")
    if old_names == new_names:
        return
    where = {n: i for i, n in enumerate(old_names)}
    missing = [n for n in new_names if n not in where]
    dropped = [n for n in old_names if n not in set(new_names)]

    def take(t, dim):
        shape = list(t.shape)
        shape[dim] = len(new_names)
        out = torch.zeros(shape, dtype=t.dtype, device=t.device)
        for j, n in enumerate(new_names):
            if n in where:
                out.select(dim, j).copy_(t.select(dim, where[n]))
        return out

    for key, dim in ((p + "fc_out.weight", 0), (p + "fc_out.bias", 0), (p + "static_params", 0)):
        if key in sd and sd[key].shape[dim] == old_n:
            sd[key] = take(sd[key], dim)
    if getattr(encoder, "use_latent_codes", False) and getattr(encoder, "latent_mode", "") == "additive":
        key = p + "latent_codes"
        if key in sd and sd[key].dim() == 2 and sd[key].shape[1] == old_n:
            sd[key] = take(sd[key], 1)
    key = "quantile_head.net.0.weight"
    if key in sd and sd[key].dim() == 2 and sd[key].shape[1] == old_n:
        sd[key] = take(sd[key], 1)
    if dropped:
        print(f"[load] sorties du champ retirees depuis ce point de reprise, ecartees : {', '.join(dropped)}")
    if missing:
        print(f"[load] AVERTISSEMENT : le point de reprise porte {old_n} sorties de champ, "
              f"et {len(missing)} des {len(new_names)} attendues y manquent. Elles sont remplies de ZEROS, "
              f"donc figees au MILIEU de leurs bornes et identiques sur tous les troncons : "
              f"{', '.join(missing)}. Ces parametres ne sont pas appris.")



def _copy_attribute(v):
    """Copie superficielle d'un attribut de module : l'etat interne de la colonne et les
    conteneurs sont modifies en place d'un pas a l'autre, les tenseurs ne le sont pas."""
    import copy
    from meandre.vertical.hydrotel_column import HydrotelColumnState
    if isinstance(v, HydrotelColumnState):
        v = copy.copy(v)
        v.snow = dict(v.snow)
        return v
    if isinstance(v, (dict, list)):
        return copy.copy(v)
    return v


class HydroModel(nn.Module):
    """End-to-end differentiable hydrological model.

    Parameters
    ----------
    n_nodes : int
        Number of graph nodes (subbasins/reaches).
    n_forcing : int
        Number of raw forcing variables (default 6: P, Tmin, Tmax, Rn, u2, ea).
    use_temperature : bool
        Enable stream temperature tracking. When True, heat loads are
        propagated through the routing network alongside discharge.
    """

    # Diagnostics dont une perte DÉRIVE : évapotranspiration MODIS, neige CanSWE, niveaux du
    # réseau de puits, et gravimétrie GRACE qui somme le sol, le manteau et le souterrain.
    # Ceux-là ne peuvent pas être détachés, sous peine d'un terme qui garde sa valeur, s'affiche
    # dans le journal et ne produit aucun gradient. Les autres le sont, c'est tout l'intérêt.
    DIAGNOSTICS_WITH_GRADIENT = frozenset({"etr", "swe", "theta1", "theta2", "theta3", "s_gw",
                                     "profondeur_nappe_m", "water_table_depth"})

    @staticmethod
    def _diagnostic_list_factory():
        """Fabrique la liste d'accumulation d'un diagnostic, selon `MEANDRE_DIAG_CPU`.

        Sur le processeur, une série journalière pèse environ 105 Mo sur une région de 2 900
        tronçons et vingt-cinq ans ; la vingtaine de variables dépasse les 8 Go d'une carte
        portable et la simulation meurt en les empilant (mesuré sur le Saint-Laurent
        sud-ouest, 2026-09-17). On déplace donc, mais on ne détache QUE ce dont aucune perte
        ne dérive : le gradient traverse les appareils, le détachement non.
        """

        # MEANDRE_DIAG_F16=1 : diagnostics non derives gardes en demi-precision sur le
        # processeur. Le Quebec entier (27 834 troncons, 25 ans) demande environ 1 Go par
        # variable en simple precision, et la trentaine de variables a epuise 29 Go
        # (2026-10-15). Trois chiffres significatifs suffisent aux climatologies mensuelles ;
        # l'audit de fermeture du bilan, lui, n'est plus lisible au dix-millieme.
        _dt_cpu = torch.float16 if settings.get("diagnostics.half_precision") else None

        class CpuList(list):
            def append(self, t):
                super().append(t.detach().to("cpu", dtype=_dt_cpu or t.dtype) if torch.is_tensor(t) else t)

        class CpuGradientList(list):
            # On ne deplace PAS : un tenseur qui garde son graphe maintient de toute facon
            # les activations sur la carte, si bien que la copie sur le processeur ne libere
            # rien et place l'indice et l'indexe sur deux appareils differents.
            def append(self, t):
                if torch.is_tensor(t) and not t.requires_grad:
                    # Hors entrainement le tenseur ne porte pas de graphe : le deplacer
                    # libere reellement la carte, et c'est la que la simulation complete
                    # d'evaluation empilait vingt-cinq ans de series.
                    super().append(t.to("cpu"))
                else:
                    super().append(t)

        if not settings.get("diagnostics.cpu"):
            return lambda field_name: list()
        # NE RETENIR QUE CE QUI SERT (2026-09-21). Garder le graphe d'un diagnostic coute la
        # memoire que `MEANDRE_DIAG_CPU` economise : avec toutes les contraintes actives, la
        # recette provinciale ne tenait plus dans huit gigaoctets. `MEANDRE_DIAG_DERIVES`
        # restreint la liste aux diagnostics dont un terme ACTIF derive ; le pilote la pose
        # depuis les poids reellement non nuls. Sans elle, tous sont retenus, ce qui reste le
        # comportement sur : un terme actif dont le diagnostic serait detache ne produirait
        # aucun gradient, defaut qui a coute deux jours.
        requested = settings.get("diagnostics.retained")
        with_gradient = (frozenset(x.strip() for x in requested.split(",") if x.strip())
                    if requested is not None else HydroModel.DIAGNOSTICS_WITH_GRADIENT)
        return lambda field_name: (CpuGradientList()
                            if field_name in with_gradient else CpuList())

    def __init__(
        self,
        n_nodes: int,
        n_forcing: int = 6,
        use_temperature: bool = True,
        n_territorial: int = 17,
        dropout: float = 0.0,
        param_mode: str = "nerf",
        soil_z1: float = 0.30,
        soil_vsa_b: float = 2.5,
        soil_quickflow_reservoir: bool = False,
        soil_quickflow_beta: float = 0.5,
        soil_separate_infil_capacity: bool = False,
        soil_frozen_gate: bool = False,
        soil_runoff_clean: bool = False,
        soil_mode: str = "meandre",
        soil_clone_substep: int = 48,
        soil_clone_krec_init: float = 1e-5,
        column_mode: str = "hydrotel",   # "hydrotel" = colonne fidèle clonée (seule restante depuis 2026-06-27 ; le natif "meandre" est retiré)
        column_theta_init_frac: float = 0.9,  # theta init = frac·thetas (init Hydrotel validé) en mode hydrotel ; 0 = garder la theta du cache
        use_frost_rankinen: bool = True,
        compile_soil: bool = False,   # mode hydrotel : torch.compile du sol seul
        use_overland_uh: bool = False,
        use_hillslope_uh: bool = False,
        melt_mode: str = "degree_day",   # "degree_day" (clone fidèle) ou "eti" (fonte radiation réelle CaSR)
        use_aquifer: bool = False,   # aquifère restituant optionnel (soutien d'étiage, meandre > Hydrotel)
        spatial_melt: bool = False,       # facteur de fonte spatialisé (NeRF C_f/4.5 module les classes)
        canopy_melt_lag: bool = False,    # seuil de fonte par classe appris (R56) au lieu du verrou calé
        soil_bounds: dict | None = None,
        field_bounds: dict | None = None,
        use_quantile_head: bool = False,
        quantile_taus: tuple[float, ...] = (0.05, 0.10, 0.25, 0.75, 0.90, 0.95),
        # PhenologyModulator (IHI Phase B étape 1) : K_c modulé par GDD
        use_phenology_modulator: bool = False,
        # Section [phenology] declaree : params, classes.
        phenology: dict | None = None,
        # Routage : "level" (balayage par niveau, historique), "operator"
        # (solve triangulaire par étages de lacs, sémantique identique) ou
        # "operator-lagged" (lacs sur stockage de la veille, un seul solve).
        routing_mode: str = "level",
        # Params de lac (k_lake, beta) appris spatialement par le NeRF plutôt
        # que scalaires globaux du LakeModule. Opt-in (change l'archi NeRF).
        predict_lake_params: bool = False,
        # Nombre de bandes de fréquences Fourier pour l'encodage (lon,lat). Les
        # coords sont projetées isotropes + normalisées [-1,1] (cf. _project_coords).
        n_coord_freqs: int = 6,
        # Largeur des couches cachees du champ spatial (neurones par couche). Meme valeur pour
        # un territoire et pour le Quebec entier tant qu'elle n'est pas posee.
        field_hidden: int = 256,
        use_latent_codes: bool = False,
        latent_dim: int = 8,
        latent_mode: str = "additive",
        routing_substeps: int = 2,
        discharge_dependent_celerity: bool = False,
        dq_beta: float = 0.4,
        dq_qref_specific: float = 0.01,
        pure_advection: bool = False,
        dynamic_atten: bool = False,
        da_beta: float = 2.0,
        da_qref_specific: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.n_forcing = n_forcing

        # Modules
        self.spatial_encoder = SpatialFieldNetwork(
            n_territorial=n_territorial,
            n_coord_freqs=n_coord_freqs,
            hidden=field_hidden,
            dropout=dropout,
            param_mode=param_mode,
            soil_bounds=soil_bounds,
            field_bounds=field_bounds,
            predict_lake_params=predict_lake_params,
            n_nodes=n_nodes,
            use_latent_codes=use_latent_codes,
            latent_dim=latent_dim,
            latent_mode=latent_mode,
        )
        # Store for SoilModule init via VerticalColumn
        self._soil_z1 = soil_z1

        # Colonne verticale. En mode "hydrotel" : clone FIDÈLE Hydrotel (Phase A).
        # Sinon : VerticalColumn native (legacy). Les deux exposent la même
        # interface column_step → ColumnOutput. Imports paresseux pour que le
        # mode hydrotel n'ait aucune dépendance sur la colonne native.
        self.column_mode = str(column_mode)
        self.column_theta_init_frac = float(column_theta_init_frac)
        # Mémorise les flags de construction de la colonne pour save() (sinon les
        # métadonnées du checkpoint hydrotel sont re-dérivées du sol natif = fausses).
        self._build_use_frost_rankinen = bool(use_frost_rankinen)
        self._build_compile_soil = bool(compile_soil)
        # Colonne native (VerticalColumn/soil.py/aquifer.py) RETIRÉE 2026-06-27
        # (ETP/baseflow déficients). Seule la HydrotelColumn fidèle subsiste.
        if self.column_mode != "hydrotel":
            raise ValueError(
                f"column_mode={self.column_mode!r} non supporté : la colonne native "
                "a été retirée (nettoyage 2026-06-27). Utiliser column_mode='hydrotel'.")
        from meandre.vertical.hydrotel_column import HydrotelColumn
        self.vertical_column = HydrotelColumn(
            use_frost=use_frost_rankinen,
            compile_soil=bool(compile_soil),
            use_hillslope_uh=bool(use_hillslope_uh),
            melt_mode=str(melt_mode),
            use_aquifer=bool(use_aquifer),
            frozen_gate_continuous=bool(soil_frozen_gate),
            spatial_melt=bool(spatial_melt),
            canopy_melt_lag=bool(canopy_melt_lag),
        )

        self.routing = RoutingLayer(
            routing_mode=routing_mode,
            routing_substeps=routing_substeps,
            scheme=settings.get("routing.scheme"),
        )
        # Célérité de canal dépendante du débit (onde cinématique, cf Hydrotel).
        self.routing.dq_celerity = bool(discharge_dependent_celerity)
        self.routing.dq_beta = float(dq_beta)
        self.routing.dq_qref_specific = float(dq_qref_specific)
        self.routing.pure_advection = bool(pure_advection)
        self.routing.dynamic_atten = bool(dynamic_atten)
        self.routing.da_beta = float(da_beta)
        self.routing.da_qref_specific = float(da_qref_specific)

        # Stream temperature module
        self.temperature: StreamTemperatureModule | None = (
            StreamTemperatureModule() if use_temperature else None
        )

        # Tête quantile optionnelle (Phase 2 v2) : offsets monotones depuis μ.
        self.use_quantile_head = use_quantile_head
        if use_quantile_head:
            from meandre.utils.quantile_head import QuantileHead
            self.quantile_head = QuantileHead(
                n_spatial_params=SpatialParams.N_PARAMS, taus=tuple(quantile_taus),
            )
        # PhenologyModulator (IHI Phase B étape 1) : K_c modulé par GDD cumulé
        self.use_phenology_modulator = use_phenology_modulator
        _ph = dict(phenology or {})
        self.phenology_classes = _ph.get("classes")
        if use_phenology_modulator:
            from meandre.temporal.phenology_modulator import PhenologyModulator
            self.phenology_modulator = PhenologyModulator(params=_ph.get("params"))

        # Muskingum K and x are now per-node spatial params from the NeRF
        # (SpatialParams.K_musk_hours and SpatialParams.x_musk).

    _MODULE_KEYS = frozenset(nn.Module().__dict__)

    def _snapshot_attributes(self) -> list:
        """Photographie les attributs simples de tous les sous-modules (hors parametres et
        sous-modules), pour rejouer un segment a l'identique pendant la retropropagation."""
        photo = []
        for m in self.modules():
            d = {k: _copy_attribute(v) for k, v in m.__dict__.items() if k not in self._MODULE_KEYS}
            photo.append((m, d))
        return photo

    def _restore_attributes(self, photo: list) -> None:
        for m, d in photo:
            for k in [k for k in m.__dict__ if k not in self._MODULE_KEYS and k not in d]:
                del m.__dict__[k]
            for k, v in d.items():
                # Copie : la colonne modifie son etat interne en place, la photo doit rester intacte.
                m.__dict__[k] = _copy_attribute(v)

    @staticmethod
    def _copy_carryover(c: dict) -> dict:
        """Copie superficielle du report d'un segment, pour que le recalcul reparte du meme."""
        return dict(c)

    def _equilibrium_start(self, forcing, state, graph, node_coords, territorial, withdrawals, day_of_year, dam_data, days) -> HydroState:
        """État d'équilibre périodique du départ à froid : les `days` premiers jours du forçage sont rejoués, état conservé, jusqu'à ce que l'eau du sol et le stock souterrain varient d'un cycle au suivant de moins de la tolérance déclarée, en moyenne sur les tronçons. Sans gradient : l'état de départ n'est pas appris."""
        days = min(int(days), forcing.shape[0])
        tolerance = float(settings.get("column.equilibrium_start_tolerance_mm"))
        max_cycles = int(settings.get("column.equilibrium_start_max_cycles"))
        statistic = settings.get("column.equilibrium_start_statistic")
        if statistic not in ("mean", "max"):
            raise ValueError(f"column.equilibrium_start_statistic inconnu : {statistic!r} (mean ou max)")
        measure = (lambda c: float(c.mean())) if statistic == "mean" else (lambda c: float(c.max()))
        cycle = dict(forcing=forcing[:days], graph=graph, node_coords=node_coords, territorial=territorial, withdrawals=withdrawals.slice(0, days), day_of_year=day_of_year[:days], dam_data=dam_data)
        self._equilibrium_running = True
        try:
            with torch.no_grad():
                _, state = self.simulate(initial_state=state, **cycle)[:2]
                soil = self.vertical_column._static["soil"]

                def soil_water_mm(s):
                    # Eau du sol et stock souterrain (nappe libre ou roc fracture, S_gw en mm) : un roc qui se remplit lentement retarde l'equilibre.
                    return 1000.0 * (s.theta1 * soil["z1"] + s.theta2 * soil["z2"] + s.theta3 * soil["z3"]) + s.S_gw

                first = previous = soil_water_mm(state)
                n_cycles, change = 1, None
                while n_cycles < max_cycles:
                    _, state = self.simulate(initial_state=state, continue_state=True, **cycle)[:2]
                    n_cycles += 1
                    current = soil_water_mm(state)
                    change = (current - previous).abs()
                    previous = current
                    if measure(change) < tolerance:
                        break
        finally:
            self._equilibrium_running = False
        converged = change is not None and measure(change) < tolerance
        if getattr(self, "keep_equilibrium_point", False):
            # Gradient de l'equilibre (trainer.equilibrium_gradient) : etat, etat interne des modules et cycle, pour rejouer le cycle avec graphe.
            from meandre.training.selection_years import capture
            self.equilibrium_point = dict(capture(self, state, 0, continue_state=True), cycle=cycle)
        if change is not None and not converged:
            # Troncons qui varient le plus au dernier cycle : indice dans le domaine et variation (mm), pour trouver ce qui ne converge pas.
            _top = torch.topk(change.detach().flatten(), k=min(5, change.numel()))
            print("[equilibre] troncons les plus lents (indice : mm au dernier cycle) : " + ", ".join(f"{int(i)} : {float(v):.1f}" for v, i in zip(_top.values, _top.indices)), flush=True)
        print(f"[equilibre] depart a l'equilibre : {n_cycles} cycles de {days} jours, {'atteint' if converged else 'NON ATTEINT'} ; variation de l'eau du sol au dernier cycle {float(change.mean()) if change is not None else float('nan'):.2f} mm en moyenne, {float(change.max()) if change is not None else float('nan'):.1f} mm au plus ; eau du sol moyenne {float(first.mean()):.0f} mm apres le premier cycle, {float(previous.mean()):.0f} mm au dernier", flush=True)
        return state.detach()

    def simulate(
        self,
        forcing: Tensor,
        initial_state: HydroState,
        graph: RiverGraph,
        node_coords: Tensor,
        territorial: TerritorialFeatures,
        withdrawals: WithdrawalData,
        day_of_year: Tensor,
        dam_data: DamData | None = None,
        tbptt_steps: int = 0,
        return_diagnostics: bool = False,
        continue_state: bool = False,
    ) -> tuple[Tensor, HydroState] | tuple[Tensor, HydroState, SimDiagnostics]:
        """Full forward pass: scan over timesteps.

        Args:
            forcing:      (n_timesteps, n_nodes, n_forcing)
            initial_state: HydroState at t=0
            graph:        RiverGraph
            node_coords:  (n_nodes, 2) [lon, lat]
            territorial:  TerritorialFeatures
            withdrawals:  WithdrawalData
            day_of_year:  (n_timesteps,) integer 1-366
            dam_data:     Optional DamData with per-timestep forced releases for
                          regulated reservoir nodes.  None = all lakes unregulated.
            tbptt_steps:  Truncated BPTT interval in timesteps.  State and
                          Q_out_prev are detached every tbptt_steps steps,
                          limiting backward-pass depth to tbptt_steps instead
                          of the full sequence length.  0 = no truncation.
                          Recommended: 90 (one season) for long sequences.
            return_diagnostics: If True, return a SimDiagnostics object as a
                          third element with per-node, per-timestep fluxes:
                          etp, etr, snowmelt, lateral_mm (mm/day),
                          q_lateral, q_upstream (m³/s).
                          Disabled by default to keep memory low during training.
        Returns:
            Q_sim:        (n_timesteps, n_nodes) simulated discharge (m3/s)
            final_state:  HydroState at t=n_timesteps
            diagnostics:  SimDiagnostics (only when return_diagnostics=True)
        """
        n_timesteps = forcing.shape[0]
        state = initial_state
        # DEPART A L'EQUILIBRE (column.equilibrium_start_days, 2026-11-28) : un depart a froid repete les premiers jours du
        # forcage, etat conserve, jusqu'a ce que l'eau du sol ne change plus d'un cycle au suivant ; la simulation poursuit ensuite cet etat.
        _equilibrium_days = int(settings.get("column.equilibrium_start_days") or 0)
        if (_equilibrium_days > 0 and state.cold and not continue_state and not getattr(self, "_equilibrium_running", False)
                and getattr(self, "column_mode", "meandre") == "hydrotel"):
            state = self._equilibrium_start(forcing, state, graph, node_coords, territorial, withdrawals, day_of_year, dam_data, _equilibrium_days)
            continue_state = True
        # Sonde du banc (variante withdrawal_scale) : facteurs sur les prelevements nets de surface et
        # souterrains ; absent de tout entrainement.
        _withdrawal_scale = getattr(self, "withdrawal_scale", None)
        if _withdrawal_scale is not None:
            from meandre.routing.withdrawals import ScaledWithdrawals
            withdrawals = ScaledWithdrawals(withdrawals, *_withdrawal_scale)

        # Schema travel_time : temps de parcours = longueur du troncon / celerite, pose sur le champ avant sa lecture.
        if self.routing.scheme == "travel_time":
            self._set_travel_time_anchor(graph)
        # Static spatial params (computed once per simulate call).
        spatial_params = self.spatial_encoder(
            node_coords, territorial.to_tensor(),
        )
        # Gradient de l'equilibre : les sorties du champ deviennent une feuille dont on lit la jacobienne du cycle.
        _leaf_hook = getattr(self, "spatial_leaf_hook", None)
        if _leaf_hook is not None:
            spatial_params = _leaf_hook(spatial_params)
        # Clone BV3C2 : charge une fois les fractions d'occupation brutes par nœud.
        if getattr(self.vertical_column, "soil_mode", "meandre") == "clone" \
                and getattr(self.vertical_column, "_clone_static", "x") is None:
            self.vertical_column.set_clone_static(territorial)
        # Latitude par nœud. node_coords = [lon, lat] ; statique, posée une fois par simulate.
        self.vertical_column._node_lat = node_coords[:, 1]
        # Colonne fidèle Hydrotel : assemble params (NeRF→clone) + init état riche.
        if getattr(self, "column_mode", "meandre") == "hydrotel":
            # Cale la theta initiale sur l'init Hydrotel validé (0.9·thetas) au lieu
            # de la valeur du cache (0.3, trop sèche → gros réservoir à remplir avant
            # de produire = déficit de volume). frac=0 garde la theta du cache.
            # continue_state : la simulation continue celle de l'appel precedent (bloc
            # suivant d'un entrainement decoupe). On ne REINITIALISE alors pas theta a
            # 0.9 de la porosite, sans quoi l'humidite du sol accumulee sur le bloc
            # precedent est perdue tous les 45 jours en meme temps que le manteau.
            frac = getattr(self, "column_theta_init_frac", 0.9)
            # Sous le depart a l'equilibre, seul un depart a froid est remis a frac de la porosite : un etat repris
            # (mise en regime chaude, annee de selection) garde ses teneurs en eau.
            if frac > 0.0 and not continue_state and (_equilibrium_days == 0 or state.cold):
                import dataclasses
                state = dataclasses.replace(
                    state,
                    theta1=frac * spatial_params.porosity_1,
                    theta2=frac * (spatial_params.porosity_3 if (getattr(self.vertical_column, "deep_slices", 0) and settings.get("column.slices_single_porosity")) else spatial_params.porosity_2),
                    theta3=frac * spatial_params.porosity_3)
            self.vertical_column.setup_simulate(
                spatial_params, territorial, node_coords, state,
                continue_state=continue_state)
            # NAPPE DE DEPART (groundwater.initial_depth_table, 2026-11-26) : seul un depart a froid la recoit ; un etat
            # repris d'une mise en regime ou d'un bloc precedent garde son stock.
            if state.cold and not continue_state and settings.get("groundwater.initial_depth_table"):
                import dataclasses
                state = dataclasses.replace(state, S_gw=self.vertical_column.initial_water_table_storage(node_coords, state.S_gw), cold=False)
        # Constante de transfert de Muskingum, en secondes. Ses BORNES sont le levier
        # (MEANDRE_KMUSK="min,max,init", cf field_network) : le troncon median mesure 2.9
        # a 3.5 km, parcouru en une heure a 1 m/s, alors que la borne inferieure par
        # defaut vaut 4 h. Une variante posant K sur la longueur du troncon a existe ici
        # (MEANDRE_KMUSK_PHYS, 2026-09-02) ; elle est RETIREE le 2026-09-03 : la longueur
        # d'un troncon de lac valait en fait sa SURFACE en metres carres (R60), ce qui
        # donnait des constantes de 167 h par lac et a invalide son banc. Agir sur les
        # bornes ne depend d'aucun attribut de longueur.
        K_musk = spatial_params.K_musk_hours * 3600.0  # hours -> seconds
        x_musk = spatial_params.x_musk

        # Params de lac par nœud (NeRF) — constants dans le temps, posés sur la
        # couche de routage avant la boucle. None si la tête n'est pas activée.
        if getattr(self.spatial_encoder, "predict_lake_params", False):
            k_lake_n, beta_lake_n = self.spatial_encoder.lake_params(
                node_coords, territorial.to_tensor(),
            )
            # Sonde du banc (variante lake_k_factor) : facteur sur la constante de vidange des lacs
            # routes ; absent de tout entrainement.
            _lake_k_factor = getattr(self.spatial_encoder, "lake_k_factor", None)
            if _lake_k_factor is not None:
                k_lake_n = k_lake_n * float(_lake_k_factor)
            self.routing._lake_k = k_lake_n
            self.routing._lake_beta = beta_lake_n
        else:
            self.routing._lake_k = None
            self.routing._lake_beta = None
        # File de convolution de l'hydrogramme geomorphologique (None si inactif)
        hgm_queue = None
        # Stock des lacs hors reseau (mm sur l'aire locale du noeud), None si inactif.
        diffuse_lake_S = None
        ow_S = None
        # Surface d'eau libre des lacs (km2, par noeud) si elle a ete posee par
        # set_lake_area(). Sinon le routage retombe sur l'aire de drainage, qui est le
        # comportement historique et qui FAUSSE la loi de vidange (cf. commentaire dans
        # RoutingLayer.__init__).
        _la = getattr(self, "_lake_area_km2", None)
        self.routing._lake_area_km2 = _la.to(forcing.device) if _la is not None else None

        Q_all: list[Tensor] = []
        T_water_all: list[Tensor] = []
        Q_out_prev = torch.zeros(self.n_nodes, device=forcing.device)
        # ETAT DU ROUTAGE REPRIS ENTRE LES BLOCS (2026-11-18). Le debit sortant de la veille et la
        # file de l'hydrogramme de versant repartaient de zero a chaque appel, meme avec
        # continue_state : l'eau en transit dans le reseau etait detruite a chaque bloc
        # d'entrainement, et le debit du premier jour d'un bloc s'ecartait de moitie de celui de
        # la simulation continue (banc tests/test_block_continuity.py). Repris detaches, comme le
        # stock des lacs.
        _routing_end = getattr(self, "_routing_end", None)
        if continue_state and _routing_end is not None and _routing_end["Q_out_prev"].shape[0] == self.n_nodes:
            Q_out_prev = _routing_end["Q_out_prev"].to(forcing.device)
            hgm_queue = _routing_end["hgm_queue"].to(forcing.device) if _routing_end["hgm_queue"] is not None else None
        # Diagnostic accumulators (only allocated when requested)
        # MEANDRE_DIAG_CPU=1 : les diagnostics sont accumulés sur le processeur plutôt que
        # sur la carte. Une série journalière par variable pèse environ 105 Mo sur une
        # région de 2 900 tronçons et vingt-cinq ans ; la vingtaine de variables dépasse
        # les 8 Go d'une carte portable, et la simulation meurt au moment de les empiler
        # (mesuré sur le Saint-Laurent sud-ouest, 2026-09-17). Les diagnostics ne sont
        # jamais dérivés : les déplacer ne change aucun résultat.
        make_list = self._diagnostic_list_factory()
        # DIAGNOSTICS GARDES (`diagnostics.kept`, 2026-10-28). Chaque diagnostic journalier du
        # Quebec entier sur 25 ans pese environ 1 Go ; la trentaine depasse les 29 Go d'Ubuntu.
        # Une analyse qui lit trois flux n'en garde que trois ; les autres valent None.
        _kept = settings.get("diagnostics.kept")
        kept_diagnostics = (frozenset(x.strip() for x in _kept.split(",") if x.strip()) if _kept else None)
        diag_lists: dict[str, list[Tensor]] = (
            {k: make_list(k) for k in ("etp", "etr", "snowmelt", "lateral_mm",
                             "q_lateral", "q_upstream", "recharge",
                             "q_baseflow", "T_water", "swe",
                             "theta1", "theta2", "theta3",
                             "s_gw", "canopy", "wetland",
                             "prod_surf", "prod_hypo", "prod_base",
                             "etr1", "etr2", "etr3",
                             "etr_mh_mm", "wet_vol_mm", "subl_mm", "etp_reach",
                             # PROFONDEUR DE GEL : calculee par Rankinen sur tout le
                             # profil (~3.2 m) mais jamais exposee, donc invisible aux
                             # diagnostics. Or son effet hydrologique est tronque a
                             # l'epaisseur de la couche 1 (15 cm) : au-dela, un gel plus
                             # profond ne change plus rien. On ne pouvait meme pas
                             # verifier si le front simule est realiste (2026-08-27).
                             "prof_gel_cm", "temps_non_traite",
                             "profondeur_nappe_m", "etr_nappe", "capillary_rise_mm", "gw_withdrawal_mm", "layer3_lateral")}
            if return_diagnostics else {}
        )
        # Lake storage state (m3); only allocated when lake nodes exist.
        # Comme l'etat interne de la colonne, il ne tient pas dans HydroState et repartait
        # donc de ZERO a chaque appel, soit tous les 45 jours a l'entrainement : un lac
        # n'avait jamais le temps de se remplir. Avec continue_state il est repris du
        # dernier appel, detache (le stockage l'est deja pas a pas dans le routage).
        has_lakes = bool(graph.is_lake.any())
        previous_lake_storage = getattr(self, "_lake_storage_end", None)
        if (has_lakes and continue_state and previous_lake_storage is not None
                and previous_lake_storage.shape[0] == self.n_nodes):
            lake_storage: Tensor | None = previous_lake_storage.detach().to(forcing.device)
        else:
            lake_storage = (
                torch.zeros(self.n_nodes, device=forcing.device) if has_lakes else None
            )
        # Use physical (un-normalised) drainage area for lake routing.
        # territorial.drainage_area_km2 may be z-score normalised (negative
        # values possible), which breaks the depth = S/area computation in
        # LakeModule.  Fall back to 1 km² per node if not available.
        if has_lakes:
            if territorial.area_km2_physical is not None:
                area_km2: Tensor | None = territorial.area_km2_physical.to(forcing.device)
            else:
                area_km2 = torch.ones(self.n_nodes, device=forcing.device)
        else:
            area_km2 = None

        # Local sub-watershed area for lateral inflow (mm/day → m³/s) conversion.
        # Must NOT use cumulative drainage area here — that would inflate q_lat
        # at downstream nodes by orders of magnitude.
        area_km2_local: Tensor | None = (
            territorial.area_km2_local.to(forcing.device)
            if territorial.area_km2_local is not None
            else None
        )

        do_temp = self.temperature is not None

        # Report d'un pas au suivant : tout ce que la boucle fait vivre d'un jour a l'autre.
        carryover = {"state": state, "Q_out_prev": Q_out_prev, "lake_storage": lake_storage, "hgm_queue": hgm_queue, "ow_S": ow_S, "diffuse_lake_S": diffuse_lake_S}

        def run_step(t: int, c: dict) -> dict:
            """Un jour de simulation ; lit et met a jour le report `c`, rend les sorties du jour."""
            state, Q_out_prev, lake_storage, hgm_queue, ow_S, diffuse_lake_S = (c["state"], c["Q_out_prev"], c["lake_storage"], c["hgm_queue"], c["ow_S"], c["diffuse_lake_S"])
            step: dict[str, Tensor] = {}
            # Truncated BPTT: detach state and Q_out at chunk boundaries
            if tbptt_steps > 0 and t > 0 and t % tbptt_steps == 0:
                state = state.detach()
                Q_out_prev = Q_out_prev.detach()
                if diffuse_lake_S is not None:
                    diffuse_lake_S = diffuse_lake_S.detach()
                if ow_S is not None:
                    ow_S = ow_S.detach()
                if getattr(self, "column_mode", "meandre") == "hydrotel":
                    self.vertical_column.detach_aux()

            enriched = forcing[t]

            # 2. Vertical balance (returns ColumnOutput)
            # Convert groundwater withdrawal (m³/s) → mm/day using local area.
            gw_w_mm: Tensor | None = None
            if area_km2_local is not None:
                gw_m3s = withdrawals.gw_withdrawal(t)
                if gw_m3s.abs().sum() > 0:
                    # mm/day = m³/s * 86400 s/day / (km² * 1e6 m²/km² / 1e3 mm/m)
                    #       = m³/s * 86.4 / km²
                    gw_w_mm = gw_m3s * 86.4 / torch.clamp(area_km2_local, min=1e-3)

            # Update GDD cumulé pour PhenologyModulator (IHI Phase B étape 1).
            # Reset chaque 1er janvier, cumule relu(T_mean - 10°C) sinon.
            if getattr(self, "use_phenology_modulator", False):
                from meandre.temporal.phenology_modulator import update_gdd_cum
                _T_mean_t = 0.5 * (forcing[t, :, 1] + forcing[t, :, 2])    # (T_min + T_max)/2
                _doy_val = day_of_year[t] if day_of_year is not None else None
                _doy_int = int(_doy_val.item()) if _doy_val is not None else 0
                state = HydroState(
                    theta1=state.theta1, theta2=state.theta2, theta3=state.theta3,
                    swe=state.swe, t_soil=state.t_soil,
                    canopy_storage=state.canopy_storage,
                    wetland_storage=state.wetland_storage,
                    S_gw=state.S_gw, T_water=state.T_water,
                    cold_content=state.cold_content,
                    gdd_cum=update_gdd_cum(state.gdd_cum, _T_mean_t, _doy_int),
                )

            if getattr(self, "column_mode", "meandre") == "hydrotel":
                if getattr(self, "use_phenology_modulator", False):
                    _doy_p = int(day_of_year[t].item()) if day_of_year is not None else None
                    if self.phenology_classes is not None:
                        self.vertical_column.phenology_classes = self.phenology_classes
                    self.vertical_column._kc_dynamic = self.phenology_modulator(state.gdd_cum, spatial_params.K_c, doy=_doy_p, lat_deg=node_coords[:, 1])
                    # Forme propre aux grandes cultures (phenology.crop_params), lue a chaque pas pour
                    # que le banc puisse la faire varier ; absente, les cultures suivent la forme principale.
                    _crop = settings.get("phenology.crop_params")
                    self.vertical_column._kc_dynamic_crop = (
                        self.phenology_modulator.crop_kc(state.gdd_cum, spatial_params.K_c, _crop, doy=_doy_p, lat_deg=node_coords[:, 1])
                        if _crop else None)
                vc_out = self.vertical_column.column_step(
                    enriched, state,
                    doy=day_of_year[t] if day_of_year is not None else None,
                    return_diagnostics=return_diagnostics,
                    gw_withdrawal_mm=gw_w_mm,
                )
            else:
                vc_out = self.vertical_column(
                    enriched, state, spatial_params,
                    return_diagnostics=return_diagnostics,
                    gw_withdrawal_mm=gw_w_mm,
                    doy=day_of_year[t] if day_of_year is not None else None,
                    phenology_modulator=(
                        self.phenology_modulator
                        if getattr(self, "use_phenology_modulator", False) else None
                    ),
                )
            state = vc_out.state

            lateral_inflow = vc_out.lateral_inflow

            # 4bis. HYDROGRAMME GÉOMORPHOLOGIQUE D'HYDROTEL (opt-in, set_hgm_kernel).
            # Hydrotel étale TOUTE la production (surface + hypodermique + base) par une
            # convolution avec un hydrogramme unitaire précalculé par UHRH (mémoire
            # <= 10 jours, onde cinématique pixel par pixel). Méandre livrait l'eau du
            # jour J au tronçon le jour J : les têtes de bassin décorrélaient (r 0.27-0.31
            # quotidien contre Hydrotel, remontant à 0.74 en mensuel — test réseau du
            # 2026-08-08). Ici : file d'attente glissante identique au C++
            # (onde_cinematique.cpp:806-886), noyau lu du cache .hgm du projet.
            _hgm_k = getattr(self, "_hgm_kernel", None)
            if _hgm_k is not None:
                if hgm_queue is None:
                    hgm_queue = torch.zeros(self.n_nodes, _hgm_k.shape[1],
                                            device=lateral_inflow.device,
                                            dtype=lateral_inflow.dtype)
                # PORTEE DU NOYAU (routing.hillslope_kernel_scope, audit du 2026-12-01) : sous « surface », seul le ruissellement de surface
                # est etale ; l'ecoulement hypodermique et de base, dont le transit de versant est deja dans sa loi, rejoint le troncon le jour meme.
                _scope = settings.get("routing.hillslope_kernel_scope")
                if _scope == "all":
                    _spread, _direct = lateral_inflow, None
                elif _scope == "surface":
                    _fast = (getattr(vc_out, "diag", None) or {}).get("prod_fast")
                    if _fast is None:
                        raise ValueError("routing.hillslope_kernel_scope = 'surface' demande la colonne d'Hydrotel, qui rend le ruissellement de surface (prod_fast)")
                    _spread = torch.minimum(torch.clamp(_fast, min=0.0), torch.clamp(lateral_inflow, min=0.0))
                    _direct = lateral_inflow - _spread
                else:
                    raise ValueError(f"routing.hillslope_kernel_scope inconnu : {_scope!r} (all ou surface)")
                hgm_queue = hgm_queue + _hgm_k.to(lateral_inflow.device) * _spread.unsqueeze(1)
                lateral_inflow = hgm_queue[:, 0] if _direct is None else hgm_queue[:, 0] + _direct
                hgm_queue = torch.cat([hgm_queue[:, 1:],
                                       torch.zeros_like(hgm_queue[:, :1])], dim=1)

            # 4quater. EVAPORATION DE L'EAU LIBRE PAR TEMPS SEC (2026-10-04, opt-in,
            # set_open_water_evaporation). La colonne n'evapore l'eau libre qu'a hauteur de la
            # pluie du jour : par temps sec, les lacs hors reseau n'evaporent rien, alors que
            # leur deficit (ETP - apport)+ represente ~0,25 mm/j sur le bassin en ete pour 8,5 %
            # d'eau libre. Ce deficit, sur la fraction f d'eau libre hors lacs routes, est retire
            # du debit lateral du noeud, dans la limite de ce qu'il porte.
            _fow = getattr(self, "_open_water_f", None)
            _owr = getattr(self, "_open_water_reservoir", None)
            if _fow is not None and _owr is not None:
                # RESERVOIR D'EAU LIBRE (2026-10-04, opt-in) : la pluie nette sur l'eau libre hors
                # lacs routes entre dans un stock S (mm sur l'aire locale) au lieu de ruisseler
                # le jour meme ; le deficit d'evaporation y est preleve ; vidange en loi de seuil
                # q = f k h^beta, h = S / f, k deduit du temps de sejour T a la hauteur h_ref.
                _vdw = getattr(vc_out, "diag", None) or {}
                _f = _fow.to(lateral_inflow.device)
                if ow_S is None:
                    _lp = getattr(self, "_ow_S_last", None)
                    ow_S = _lp.to(lateral_inflow.device) if (continue_state and _lp is not None and _lp.shape == lateral_inflow.shape) else torch.zeros_like(lateral_inflow)
                _in = _vdw.get("ruiss_eau_mm", torch.zeros_like(lateral_inflow)) * _owr["part"].to(lateral_inflow.device)
                _in = torch.minimum(_in, torch.clamp(lateral_inflow, min=0.0))
                lateral_inflow = lateral_inflow - _in
                ow_S = ow_S + _in
                _Ew = torch.clamp(_vdw.get("etp_eau", _vdw["etp"]) - _vdw["apport"], min=0.0) * _f if ("etp" in _vdw and "apport" in _vdw) else torch.zeros_like(ow_S)
                if not _owr.get("evap_lateral"):
                    _Ew = torch.minimum(_Ew, ow_S)
                    ow_S = ow_S - _Ew
                _k = 1.0 / (_owr["T"] * _owr["h_ref"] ** (_owr["beta"] - 1.0))
                _h = ow_S / torch.clamp(_f, min=1e-6) * 1e-3
                _q = torch.minimum(_f * _k * torch.pow(_h + 1e-9, _owr["beta"]) * 1e3, ow_S)
                ow_S = ow_S - _q
                lateral_inflow = lateral_inflow + _q
                if _owr.get("evap_lateral"):
                    # Evaporation prise sur le debit lateral comme sans reservoir (R285) : un lac
                    # reel evapore l'eau que lui apporte son bassin, pas seulement sa propre pluie.
                    _Ew = torch.minimum(_Ew, torch.clamp(lateral_inflow, min=0.0))
                    lateral_inflow = lateral_inflow - _Ew
                self._ow_S_last = ow_S.detach()
                self._open_water_evap_last = _Ew.detach()
            elif _fow is not None and getattr(self, "_distributed_lakes", None) is None:
                # Avec les lacs hors reseau, c'est leur module qui evapore cette meme surface
                # (4ter) : la retirer ici aussi la compterait deux fois (2026-11-04, R494).
                _vdw = getattr(vc_out, "diag", None) or {}
                if "etp" in _vdw and "apport" in _vdw:
                    _Ew = torch.clamp(_vdw.get("etp_eau", _vdw["etp"]) - _vdw["apport"], min=0.0) * _fow.to(lateral_inflow.device)
                    _Ew = torch.minimum(_Ew, torch.clamp(lateral_inflow, min=0.0))
                    lateral_inflow = lateral_inflow - _Ew
                    self._open_water_evap_last = _Ew.detach()

            # 4ter. LACS HORS RESEAU (2026-10-02, opt-in, set_distributed_lakes). Le routage ne
            # stocke l'eau qu'aux noeuds-lacs ; sur le bassin 052805, 4,9 km2 de lacs routes pour
            # 70 km2 d'eau libre. Ici, une part rd de la production locale traverse un reservoir
            # de surface f (fraction d'eau libre hors lacs routes), rd = 1 - exp(-c f) ; vidange
            # q = f k h^beta, h la hauteur au-dessus du seuil (m), comme les lacs routes.
            # Le deficit d'evaporation (ETP - apport)+ est retire sur la surface du lac.
            _ld = getattr(self, "_distributed_lakes", None)
            if _ld is not None:
                _f = _ld["f"].to(lateral_inflow.device)
                _kc = self.distributed_lakes_values()
                _rd = _kc["share"].to(_f.device)
                if diffuse_lake_S is None:
                    # repris du dernier appel comme le stock des lacs routes (continue_state)
                    _lp = getattr(self, "_diffuse_lake_last", None)
                    if continue_state and _lp is not None and _lp.shape == lateral_inflow.shape:
                        diffuse_lake_S = _lp.to(lateral_inflow.device)
                    else:
                        diffuse_lake_S = torch.zeros_like(lateral_inflow)
                # Le ruissellement des processus declares (debordement commande par la nappe)
                # contourne les lacs : il rejoint la riviere le jour meme (2026-11-04, R492),
                # sauf si lakes.spill_bypass est faux (2026-11-05, R501).
                _vd0 = getattr(vc_out, "diag", None) or {}
                _bypass = torch.clamp(torch.minimum(_vd0.get("ruiss_declare_mm", torch.zeros_like(lateral_inflow)), lateral_inflow), min=0.0)
                if not settings.get("lakes.spill_bypass"):
                    _bypass = torch.zeros_like(_bypass)
                _in = _rd * (lateral_inflow - _bypass)
                _h = torch.clamp(diffuse_lake_S, min=0.0) / torch.clamp(_f, min=1e-6) * 1e-3
                _q = _f * _kc["k"] * torch.pow(_h + 1e-9, _ld["beta"]) * 1e3
                _q = torch.minimum(_q, diffuse_lake_S + _in)
                _E = (torch.clamp(_vd0.get("etp_eau", _vd0["etp"]) - _vd0["apport"], min=0.0) * _f) if ("etp" in _vd0 and "apport" in _vd0) else torch.zeros_like(_q)
                _E = torch.minimum(_E, diffuse_lake_S + _in - _q)
                diffuse_lake_S = torch.clamp(diffuse_lake_S + _in - _q - _E, min=0.0)
                lateral_inflow = (1.0 - _rd) * (lateral_inflow - _bypass) + _bypass + _q
                self._diffuse_lake_last = diffuse_lake_S.detach()

            # 4. Temperature lateral heat load
            H_lateral = None
            T_air_t = None
            R_n_t = None
            if do_temp:
                T_air_t = 0.5 * (forcing[t, :, 1] + forcing[t, :, 2])
                R_n_t = forcing[t, :, 3]
                _area = area_km2_local if area_km2_local is not None else (
                    area_km2 if area_km2 is not None else
                    torch.ones(self.n_nodes, device=forcing.device)
                )
                H_lateral, _ = self.temperature.lateral_heat_load(
                    T_air_t,
                    vc_out.snowmelt,
                    vc_out.Q_baseflow,
                    lateral_inflow,
                    spatial_params.T_gw,
                    _area,
                )

            # EVAPORATION DES LACS (2026-10-02). Le module de lac sait evaporer, mais le routage
            # lui passait E = 0 ; l'eau libre n'evaporait que dans la colonne, plafonnee par la
            # pluie du jour (seul l'excedent ruisselle), donc rien les jours secs. Le DEFICIT
            # (ETP - apport)+ est retire du stock du lac, sur sa surface ; la part couverte par
            # la pluie reste dans la colonne, sans double compte. MEANDRE_EVAP_LACS=0 restitue
            # l'ancien routage.
            _vd = getattr(vc_out, "diag", None) or {}
            if settings.get("routing.lake_evaporation") and "etp" in _vd and "apport" in _vd:
                self.routing._lake_evap_mm = torch.clamp(_vd.get("etp_eau", _vd["etp"]) - _vd["apport"], min=0.0).detach()
            else:
                self.routing._lake_evap_mm = None
            # 5. Routing
            Q_out, lake_storage, T_water_t = self.routing(
                lateral_inflow, graph, Q_out_prev,
                withdrawals, t,
                K_musk, x_musk,
                lake_storage=lake_storage,
                area_km2=area_km2,
                dam_data=dam_data,
                area_km2_local=area_km2_local,
                H_lateral=H_lateral,
                T_air=T_air_t,
                R_n=R_n_t,
                K_atm=spatial_params.K_atm if do_temp else None,
            )

            Q_out_prev = Q_out
            step["Q"] = Q_out
            if do_temp and T_water_t is not None:
                step["T_water_route"] = T_water_t

            # Collect diagnostics
            if return_diagnostics:
                step["etp"] = vc_out.diag["etp"]
                step["etr"] = vc_out.diag["etr"]
                step["snowmelt"] = vc_out.diag["snowmelt"]
                for _k in ("etr_mh_mm", "wet_vol_mm", "subl_mm", "etp_reach", "prof_gel_cm", "temps_non_traite",
                           "profondeur_nappe_m", "etr_nappe", "capillary_rise_mm", "gw_withdrawal_mm", "layer3_lateral"):
                    # La colonne nomme `untreated_time` ce que le fichier de sortie nomme `temps_non_traite` : depuis le
                    # renommage du 2026-10-28 ce diagnostic n'etait plus collecte (corrige le 2026-11-18).
                    # De meme, la colonne publie `frost_depth_cm` ce que la sortie nomme `prof_gel_cm` : la profondeur de gel n'etait plus collectee (corrige le 2026-11-24).
                    _source = {"temps_non_traite": "untreated_time", "prof_gel_cm": "frost_depth_cm"}.get(_k, _k)
                    if _source in vc_out.diag:
                        step[_k] = vc_out.diag[_source]
                for _k in ("prod_surf", "prod_hypo", "prod_base", "etr1", "etr2", "etr3"):
                    if _k in vc_out.diag:
                        step[_k] = vc_out.diag[_k]
                step["lateral_mm"] = vc_out.diag["lateral_mm"]
                step["recharge"] = vc_out.recharge
                step["q_baseflow"] = vc_out.Q_baseflow
                conv_area = area_km2_local if area_km2_local is not None else area_km2
                q_lat_m3s = (
                    lateral_inflow * 1e-3 * conv_area * 1e6 / 86400.0
                    if conv_area is not None else lateral_inflow
                )
                q_up = torch.zeros(self.n_nodes, device=forcing.device)
                if graph.n_edges > 0:
                    q_up.scatter_add_(
                        0, graph.edge_index[1],
                        Q_out[graph.edge_index[0]],
                    )
                step["q_lateral"] = q_lat_m3s
                step["q_upstream"] = q_up
                step["swe"] = state.swe
                step["theta1"] = state.theta1
                step["theta2"] = state.theta2
                step["theta3"] = state.theta3
                step["s_gw"] = state.S_gw
                step["canopy"] = state.canopy_storage
                step["wetland"] = state.wetland_storage
                step["T_water"] = (
                    T_water_t if T_water_t is not None
                    else torch.full((self.n_nodes,), float('nan'), device=forcing.device)
                )
            c.update(state=state, Q_out_prev=Q_out_prev, lake_storage=lake_storage, hgm_queue=hgm_queue, ow_S=ow_S, diffuse_lake_S=diffuse_lake_S)
            return step

        def store_step(step: dict) -> None:
            Q_all.append(step.pop("Q"))
            _tw = step.pop("T_water_route", None)
            if _tw is not None:
                T_water_all.append(_tw)
            for key, _v in step.items():
                if kept_diagnostics is None or key in kept_diagnostics:
                    diag_lists[key].append(_v)

        # ── Main simulation loop (interleaved vertical + routing) ──────
        # RECALCUL PAR SEGMENTS (MEANDRE_SEGMENT_GRADIENT, en jours ; 0 = inactif). Seuls les
        # reports aux bornes des segments restent en memoire ; l'interieur de chaque segment est
        # recalcule pendant la retropropagation (Chen et al. 2016, gradient checkpointing). La
        # memoire ne croit plus avec la longueur du bloc : l'horizon du gradient ne depend plus
        # de la taille du domaine, et le gradient reste celui d'un seul passage.
        _seg = int(settings.get("compute.gradient_segments"))
        if _seg > 0 and torch.is_grad_enabled() and n_timesteps > _seg:
            from torch.utils.checkpoint import checkpoint
            snapshots: dict[int, list] = {}

            def _segment(k: int, t0: int, t1: int, c: dict):
                # Au recalcul, les attributs des modules (etat interne de la colonne, stock des
                # lacs, operateur de routage) valent ceux de la FIN de la simulation : on remet
                # ceux du debut du segment, puis on rend ceux de la fin.
                current_value = None
                if k in snapshots:
                    current_value = self._snapshot_attributes()
                    self._restore_attributes(snapshots[k])
                else:
                    snapshots[k] = self._snapshot_attributes()
                try:
                    c = self._copy_carryover(c)
                    steps = [run_step(t, c) for t in range(t0, t1)]
                    stacked = {key: torch.stack([x[key] for x in steps]) for key in steps[0]}
                finally:
                    if current_value is not None:
                        self._restore_attributes(current_value)
                return stacked, c

            for k, t0 in enumerate(range(0, n_timesteps, _seg)):
                t1 = min(t0 + _seg, n_timesteps)
                stacked, carryover = checkpoint(_segment, k, t0, t1, carryover, use_reentrant=False)
                for _i in range(t1 - t0):
                    store_step({key: v[_i] for key, v in stacked.items()})
        else:
            for t in range(n_timesteps):
                store_step(run_step(t, carryover))
        state, lake_storage = carryover["state"], carryover["lake_storage"]
        self._routing_end = {"Q_out_prev": carryover["Q_out_prev"].detach(), "hgm_queue": carryover["hgm_queue"].detach() if carryover["hgm_queue"] is not None else None}

        # Stockage des lacs en fin d'appel, pour le bloc suivant (continue_state).
        self._lake_storage_end = (
            lake_storage.detach() if lake_storage is not None else None
        )

        # Empty sequence (e.g. zero-length spinup): return zeros
        if n_timesteps == 0:
            Q_sim = torch.zeros(0, self.n_nodes, device=forcing.device)
            if not return_diagnostics:
                return Q_sim, state
            z = torch.zeros(0, self.n_nodes, device=forcing.device)
            return Q_sim, state, SimDiagnostics(
                etp=z, etr=z, snowmelt=z, lateral_mm=z,
                recharge=z, q_baseflow=z, q_lateral=z, q_upstream=z,
            )

        Q_sim = torch.stack(Q_all, dim=0)

        if not return_diagnostics:
            return Q_sim, state

        # `pop` libere chaque liste des qu'elle est empilee : sans lui, listes et piles
        # coexistent et la memoire des diagnostics double au dernier moment. Une liste vide
        # (diagnostic absent de la colonne, ou ecarte par `diagnostics.kept`) donne None.
        def stack_diagnostic(name):
            values = diag_lists.pop(name, None)
            return torch.stack(values, dim=0) if values else None

        diagnostics = SimDiagnostics(
            etp=stack_diagnostic("etp"),
            etr=stack_diagnostic("etr"),
            snowmelt=stack_diagnostic("snowmelt"),
            lateral_mm=stack_diagnostic("lateral_mm"),
            etr_mh=stack_diagnostic("etr_mh_mm"),
            wet_vol=stack_diagnostic("wet_vol_mm"),
            sublimation=stack_diagnostic("subl_mm"),
            etp_reach=stack_diagnostic("etp_reach"),
            frost_depth_cm=stack_diagnostic("prof_gel_cm"),
            prod_surf=stack_diagnostic("prod_surf"),
            prod_hypo=stack_diagnostic("prod_hypo"),
            layer3_lateral=stack_diagnostic("layer3_lateral"),
            prod_base=stack_diagnostic("prod_base"),
            # ETR par couche (2026-10-02) : d'ou l'evapotranspiration prend son eau.
            etr1=stack_diagnostic("etr1"),
            etr2=stack_diagnostic("etr2"),
            etr3=stack_diagnostic("etr3"),
            untreated_time=stack_diagnostic("temps_non_traite"),
            water_table_depth=stack_diagnostic("profondeur_nappe_m"),
            etr_water_table=stack_diagnostic("etr_nappe"),
            capillary_rise=stack_diagnostic("capillary_rise_mm"),
            gw_withdrawal=stack_diagnostic("gw_withdrawal_mm"),
            q_lateral=stack_diagnostic("q_lateral"),
            q_upstream=stack_diagnostic("q_upstream"),
            recharge=stack_diagnostic("recharge"),
            q_baseflow=stack_diagnostic("q_baseflow"),
            swe=stack_diagnostic("swe"),
            theta1=stack_diagnostic("theta1"),
            theta2=stack_diagnostic("theta2"),
            theta3=stack_diagnostic("theta3"),
            s_gw=stack_diagnostic("s_gw"),
            canopy=stack_diagnostic("canopy"),
            wetland=stack_diagnostic("wetland"),
            T_water=stack_diagnostic("T_water"),
            water_depth_m=self._water_depth(Q_sim, graph, spatial_params),
        )
        return Q_sim, state, diagnostics

    @staticmethod
    def _water_depth(Q, graph, sp):
        """Profondeur d'eau par tronçon, en mètres, quand la largeur est connue.

        Manning en section large, où le rayon hydraulique se confond avec la profondeur :
        Q = (1/n) w h^(5/3) racine(S), donc h = (Q n / (w racine(S)))^(3/5). L'approximation
        vaut tant que la largeur dépasse vingt fois la profondeur, ce qui est le cas des
        tronçons que l'altimétrie satellitaire observe, larges de plus de cent mètres.

        C'est l'observable de SWOT, qui mesure une élévation de surface libre et non un débit,
        et c'est le seul endroit du modèle où le coefficient de Manning agit : il sort du
        champ spatial depuis toujours et rien ne le lisait.

        Retourne None faute de largeur : la géométrie du lit n'existe pas dans toutes les
        bases, et une profondeur inventée serait pire qu'une absence.
        """
        width = getattr(graph, "reach_width_m", None)
        manning = getattr(sp, "manning_n", None) if sp is not None else None
        if width is None or manning is None:
            return None
        slope = getattr(graph, "node_slope", None)
        if slope is None:
            return None
        w = width.to(Q.device).clamp(min=1.0)
        s_ = slope.to(Q.device).clamp(min=1e-5)
        return (Q.clamp(min=1e-4) * manning.to(Q.device) / (w * s_.sqrt())) ** 0.6

    # ---- Uncertainty regularisation ----

    # ---- Persistence ----

    def save(self, path: str | Path) -> None:
        # FICHE D'EXÉCUTION (dette #6 du registre, traitée le 2026-08-17). Un point de
        # reprise ne définissait PAS un modèle : occupation du sol, milieux humides,
        # phénologie, noyau de versant, lacs, aquifère et ETP sont posés par le script
        # d'entraînement et n'étaient pas sauvegardés — cinq évaluations faussées en
        # quatre jours (0.6051 mesuré 0.4449, 0.781 mesuré 0.735...). load() compare
        # désormais la fiche à l'état du modèle et avertit sur chaque écart.
        record = {
            "t_neige_seuil": float(getattr(self.vertical_column, "t_neige_seuil", 0.0)),
            "land_cover": getattr(self.vertical_column, "_land_cover", None) is not None,
            "phenology": getattr(self.vertical_column, "_pheno", None) is not None,
            "hgm": getattr(self, "_hgm_kernel", None) is not None,
            "lake_area": getattr(self, "_lake_area_km2", None) is not None,
        }
        # RECETTE (inventaire du 2026-09-03) : la fiche ci-dessus dit l'etat du MODELE,
        # pas ce qui l'a produit. Soixante-dix reglages de physique ne vivaient que dans
        # le bloc de variables du script shell qui lancait l'entrainement. On les capture
        # ici, dans le point de reprise, et on ecrit le meme contenu en TOML lisible a
        # cote du fichier.
        from meandre.utils.recipe import capture_recipe, write_recipe_toml
        recipe = capture_recipe()
        # Le dossier des points de reprise n'est pas suivi par git : une copie neuve du code ne l'a pas (2026-11-07).
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "spatial_field_names": [f.name for f in dataclasses.fields(SpatialParams)],
            "fiche_execution": record,
            "recipe": recipe,
            "init_kwargs": {
                "n_nodes": self.n_nodes,
                "n_forcing": self.n_forcing,
                "use_temperature": self.temperature is not None,
                "n_territorial": self.spatial_encoder.n_territorial,
                "dropout": self.spatial_encoder.drop1.p if hasattr(self.spatial_encoder, "drop1") else 0.0,
                "use_quantile_head": getattr(self, "use_quantile_head", False),
                "quantile_taus": (
                    tuple(self.quantile_head.taus)
                    if getattr(self, "use_quantile_head", False)
                    else (0.05, 0.10, 0.25, 0.75, 0.90, 0.95)
                ),
                "use_phenology_modulator": getattr(self, "use_phenology_modulator", False),
                "routing_mode": getattr(self.routing, "routing_mode", "level"),
                "routing_substeps": getattr(self.routing.muskingum, "n_substeps", 2),
                "discharge_dependent_celerity": getattr(self.routing, "dq_celerity", False),
                "dq_beta": getattr(self.routing, "dq_beta", 0.4),
                "dq_qref_specific": getattr(self.routing, "dq_qref_specific", 0.01),
                "pure_advection": getattr(self.routing, "pure_advection", False),
                "dynamic_atten": getattr(self.routing, "dynamic_atten", False),
                "da_beta": getattr(self.routing, "da_beta", 2.0),
                "da_qref_specific": getattr(self.routing, "da_qref_specific", 0.05),
                "predict_lake_params": getattr(self.spatial_encoder, "predict_lake_params", False),
                "use_latent_codes": getattr(self.spatial_encoder, "use_latent_codes", False),
                "latent_dim": getattr(self.spatial_encoder, "latent_dim", 8) or 8,
                "field_hidden": (self.spatial_encoder.fc1.out_features
                                 if hasattr(self.spatial_encoder, "fc1") else 256),
                "latent_mode": getattr(self.spatial_encoder, "latent_mode", "additive"),
                "soil_quickflow_reservoir": getattr(self.vertical_column.soil, "use_quickflow_reservoir", False),
                "soil_quickflow_beta": getattr(self.vertical_column.soil, "quickflow_beta", 0.5),
                "soil_separate_infil_capacity": getattr(self.vertical_column.soil, "use_separate_infil_capacity", False),
                "soil_frozen_gate": getattr(self.vertical_column.soil, "use_frozen_gate", False),
                "soil_runoff_clean": getattr(self.vertical_column.soil, "runoff_clean", False),
                "soil_mode": getattr(self.vertical_column, "soil_mode", "meandre"),
                "soil_clone_substep": getattr(getattr(self.vertical_column, "soil_clone", None), "n_substep", 48),
                "soil_clone_krec_init": 1e-5,  # init scalaire seul ; cl_krec_raw appris est dans le state_dict
                # Flags de construction (corrects pour TOUTE colonne, y c. hydrotel ;
                # ne pas re-dériver du sol natif qui n'existe pas en mode hydrotel).
                "use_frost_rankinen": getattr(self, "_build_use_frost_rankinen", True),
                "compile_soil": getattr(self, "_build_compile_soil", False),
                "column_mode": getattr(self, "column_mode", "meandre"),
                "column_theta_init_frac": getattr(self, "column_theta_init_frac", 0.9),
                "use_overland_uh": getattr(self.vertical_column, "use_overland_uh", False),
                "use_hillslope_uh": getattr(self.vertical_column, "use_hillslope_uh", False),
                "melt_mode": getattr(self.vertical_column, "melt_mode", "degree_day"),
                "spatial_melt": getattr(self.vertical_column, "spatial_melt", False),
                "canopy_melt_lag": getattr(self.vertical_column, "canopy_melt_lag", False),
                "use_aquifer": getattr(self.vertical_column, "use_aquifer", False),
            },
        }, path)
        # Document accompagnant, lisible sans torch : meme contenu en TOML a cote du
        # point de reprise. Un echec d'ecriture n'est jamais fatal.
        write_recipe_toml(path, recipe, record,
                            {"n_nodes": self.n_nodes, "n_forcing": self.n_forcing,
                             "column_mode": getattr(self, "column_mode", None),
                             "routing_mode": getattr(self.routing, "routing_mode", None)})

    def _set_travel_time_anchor(self, graph: RiverGraph) -> None:
        """Pose sur le champ le temps de parcours de chaque troncon, longueur / celerite declaree.

        La longueur d'un troncon est celle de l'arete qui le quitte (`edge_attr[:, 0]`, en metres). Un
        troncon sans aval (exutoire) prend la longueur mediane des rivieres. Un lac route n'a pas de temps
        de parcours : son retard vient du module de lac (sa colonne de longueur porte la racine de sa surface)."""
        if getattr(self, "_travel_time_graph", None) is graph:
            return
        n = graph.n_nodes
        length = torch.full((n,), float("nan"))
        if graph.edge_index.numel() > 0:
            length[graph.edge_index[0].cpu()] = graph.edge_attr[:, 0].cpu().float()
        lake = graph.is_lake.cpu()
        river = torch.isfinite(length) & ~lake
        length = torch.where(torch.isfinite(length), length, length[river].median() if bool(river.any()) else torch.tensor(1000.0))
        length = torch.where(lake, torch.full_like(length, float("nan")), length)
        _bounds = settings.get("routing.muskingum_k_hours")
        self.spatial_encoder.set_routing_anchor(length / 1000.0, celerity_ms=float(settings.get("routing.celerity_m_per_s")), k_min_h=0.0, k_max_h=float(_bounds[1]), wave_factor=1.0)
        self._travel_time_graph = graph

    def set_hgm_kernel(self, kernel) -> None:
        """Pose le noyau de l'hydrogramme geomorphologique d'Hydrotel, (n_nodes, L),
        chaque ligne sommant a 1 (forme temporelle seulement, le volume est conserve).
        None = comportement historique (livraison le jour meme)."""
        if kernel is None:
            self._hgm_kernel = None
            return
        import torch as _t
        k = _t.as_tensor(kernel, dtype=_t.float32)
        k = k / k.sum(dim=1, keepdim=True).clamp(min=1e-12)
        self._hgm_kernel = k

    def set_open_water_evaporation(self, f) -> None:
        """Pose la fraction d'eau libre par noeud (hors lacs routes) dont le deficit
        d'evaporation (ETP - apport)+ est retire du debit lateral. f=None l'eteint."""
        self._open_water_f = f

    def set_open_water_reservoir(self, part, T, beta, h_ref, evap_lateral=False) -> None:
        """Fait passer la pluie nette sur l'eau libre par un reservoir (voir la boucle). part :
        part de la pluie nette sur l'eau libre de la colonne qui revient a l'eau libre hors lacs
        routes (tenseur n_nodes) ; T temps de sejour (jours) a la hauteur h_ref (m) ; beta
        exposant de la loi de vidange. Exige set_open_water_evaporation. part=None l'eteint.
        evap_lateral : le deficit d'evaporation est pris sur le debit lateral (R285) et non dans
        le seul stock, forme refutee par R287 parce que le stock est vide par temps sec."""
        self._open_water_reservoir = None if part is None else dict(part=part, T=float(T), beta=float(beta), h_ref=float(h_ref), evap_lateral=bool(evap_lateral))

    def set_distributed_lakes(self, f, c, T, beta, h_ref, bounds, learn=(), runoff_mm_day=None) -> None:
        """Pose les lacs hors reseau. f : fraction d'eau libre du noeud hors lacs routes
        (tenseur n_nodes). Part de la production locale qui les traverse rd = 1 - exp(-c f),
        continue et bornee par 1. Vidange q = f k h^beta, h hauteur au-dessus du seuil (m),
        parametree par le temps de sejour T (jours) a la hauteur h_ref : k = 1 / (T h_ref^(beta-1)).
        c et T sont bornes en douceur, sigmoide en espace logarithmique entre bounds[nom] =
        (min, max), comme les champs du reseau spatial ; learn nomme les appris parmi "c", "T"
        (parametres lakes_learn_c et lakes_learn_T). f=None retire le reservoir.

        runoff_mm_day (tenseur n_nodes, ecoulement moyen du noeud) : le sejour n'est plus un
        nombre unique mais se deduit du volume des lacs et de l'eau qui les traverse, T = D f / (rd R),
        D la hauteur d'eau mobilisable des lacs (mm), f leur fraction de surface, rd la part de la
        production qui les traverse, R l'ecoulement moyen ; T porte alors D (mm), borne par bounds["T"]."""
        if f is None:
            self._distributed_lakes = None
            return
        import math
        for field_name, v in (("c", c), ("T", T)):
            lo, hi = (math.log(float(x)) for x in bounds[field_name])
            fr = min(max((math.log(float(v)) - lo) / (hi - lo), 1e-4), 1 - 1e-4)
            t = torch.tensor(math.log(fr / (1 - fr)), device=f.device)
            if field_name in learn:
                setattr(self, f"lakes_learn_{field_name}", nn.Parameter(t))
            else:
                self.register_buffer(f"lakes_fixed_{field_name}", t, persistent=False)
        self._distributed_lakes = dict(f=f, beta=float(beta), h_ref=float(h_ref), bounds={k2: tuple(float(x) for x in v2) for k2, v2 in bounds.items()}, learn=tuple(learn), runoff=runoff_mm_day)

    # Noms lisibles de la section [lakes] apprenables, vers les noms internes (c, T) que portent
    # les paramètres stockés lakes_learn_c et lakes_learn_T des points de reprise.
    LAKES_LEARNABLE = {"share_coefficient": "c", "mobilizable_depth_mm": "T", "residence_days": "T"}

    def set_distributed_lakes_from_settings(self, f, precip_mm_day, learn=None) -> None:
        """Pose les lacs hors reseau selon la section [lakes] des reglages declares.

        f : fraction d'eau libre hors lacs routes (tenseur n_nodes) ; precip_mm_day : precipitation
        moyenne du noeud, convertie en ecoulement moyen par lakes.runoff_ratio quand le sejour se
        deduit du volume. learn : noms lisibles des parametres appris ; None, lakes.learn.
        Le second parametre interne, T, porte la hauteur mobilisable (mm) si
        lakes.residence_from_volume, sinon le sejour uniforme (jours), chacun avec ses bornes."""
        from meandre.utils import settings
        from_volume = bool(settings.get("lakes.residence_from_volume"))
        t_name = "mobilizable_depth_mm" if from_volume else "residence_days"
        t_bounds = "lakes.mobilizable_depth_bounds_mm" if from_volume else "lakes.residence_bounds_days"
        learn = tuple(settings.get("lakes.learn") if learn is None else learn)
        for name in learn:
            if name not in ("share_coefficient", t_name):
                raise ValueError(f"lakes.learn : '{name}' n'est pas apprenable ici, choisir parmi share_coefficient et {t_name}")
        bounds = {"c": tuple(settings.get("lakes.share_bounds")), "T": tuple(settings.get(t_bounds))}
        runoff = precip_mm_day * float(settings.get("lakes.runoff_ratio")) if from_volume else None
        self.set_distributed_lakes(f, float(settings.get("lakes.share_coefficient")), float(settings.get(f"lakes.{t_name}")), float(settings.get("lakes.outflow_exponent")), float(settings.get("lakes.reference_height_m")), bounds, learn=tuple(self.LAKES_LEARNABLE[n] for n in learn), runoff_mm_day=runoff)
        self._lakes_runoff = runoff

    def distributed_lakes_values(self) -> dict:
        """Valeurs courantes des lacs hors reseau : c, T (jours) et k qui s'en deduit."""
        import math
        ld = self._distributed_lakes
        out = {}
        for field_name in ("c", "T"):
            t = getattr(self, f"lakes_learn_{field_name}", None)
            if t is None:
                t = getattr(self, f"lakes_fixed_{field_name}")
            lo, hi = (math.log(x) for x in ld["bounds"][field_name])
            out[field_name] = torch.exp(lo + (hi - lo) * torch.sigmoid(t))
        # Part de la production locale qui traverse les lacs : mesuree sur la topographie si lakes.share_table est pose (set_lake_share), sinon 1 - exp(-c f).
        measured = getattr(self, "_lake_share_measured", None)
        out["share"] = measured.to(ld["f"].device) if measured is not None else 1.0 - torch.exp(-out["c"] * ld["f"])
        if ld.get("runoff") is not None:
            # sejour deduit du volume des lacs : T = D f / (rd R), D en mm (2026-11-05)
            out["D"] = out["T"]
            rd = out["share"]
            out["T"] = torch.clamp(out["D"] * ld["f"] / torch.clamp(rd * ld["runoff"], min=1e-6), min=1.0)
        out["k"] = 1.0 / (out["T"] * ld["h_ref"] ** (ld["beta"] - 1.0))
        return out

    def set_lake_share(self, share) -> None:
        """Pose la part mesuree de la production locale qui traverse un plan d'eau hors reseau, par noeud (tenseur, entre 0 et 1) ; None revient a 1 - exp(-c f) (lakes.share_table, 2026-11-25)."""
        self._lake_share_measured = None if share is None else torch.clamp(torch.as_tensor(share, dtype=torch.float32), 0.0, 1.0)

    def set_lake_area(self, lake_area_km2) -> None:
        """Pose la surface d'EAU LIBRE des noeuds-lacs (km2, tenseur de taille n_nodes).

        Le module de lac calcule la hauteur d'eau comme S/A. Sans cet appel il recoit
        l'aire de DRAINAGE du troncon, mediane 175x la surface reelle du plan d'eau
        (verifie sur HydroLAKES, 3213 noeuds-lacs, 2026-08-07), ce qui fausse la loi
        Q = k*(S/A)^beta*A. Poser None retablit le comportement historique.
        """
        if lake_area_km2 is None:
            self._lake_area_km2 = None
            return
        import torch as _t
        self._lake_area_km2 = _t.clamp(_t.as_tensor(lake_area_km2, dtype=_t.float32), min=1e-3)

    def keep_start_under_new_slopes(self) -> bool:
        """Garde le facteur du lit du point de reprise quand la pente de river_bed_factor change (`field_constraints.river_bed_slope_from`) ; rend vrai si la sortie a ete remise a l'echelle."""
        before = float(settings.get("field_constraints.river_bed_slope_from"))
        now = float(settings.get("field_constraints.river_bed_slope"))
        if before <= 0.0 or before == now:
            return False
        self.spatial_encoder.rescale_raw_output("river_bed_factor", before / now)
        return True

    def load(self, path: str | Path) -> None:
        """Load weights and module flags into this model instance in-place."""
        device = next(self.parameters()).device
        checkpoint = torch.load(path, map_location=device)
        _f = checkpoint.get("fiche_execution") if isinstance(checkpoint, dict) else None
        if _f:
            _act = {
                "t_neige_seuil": float(getattr(self.vertical_column, "t_neige_seuil", 0.0)),
                "land_cover": getattr(self.vertical_column, "_land_cover", None) is not None,
                "phenology": getattr(self.vertical_column, "_pheno", None) is not None,
                "hgm": getattr(self, "_hgm_kernel", None) is not None,
                "lake_area": getattr(self, "_lake_area_km2", None) is not None,
            }
            for _k, _v in _act.items():
                if _k in _f and _f[_k] != _v:
                    print(f"[load] AVERTISSEMENT fiche d'exécution : le point de reprise "
                          f"attendait {_k}={_f[_k]}, le modèle a {_v} — scores FAUX si "
                          f"ce n'est pas volontaire")
        # RECETTE : les variables d'environnement qui pilotaient l'entrainement. Un ecart
        # sur l'une d'elles change la physique sans rien changer aux poids, ce qui rend un
        # score incomparable. Les chemins de deploiement sont ignores : ils changent
        # legitimement d'une machine a l'autre.
        # "recette" : cle des points de reprise d'avant le 2026-10-26.
        _rec = (checkpoint.get("recipe") or checkpoint.get("recette")) if isinstance(checkpoint, dict) else None
        if _rec:
            from meandre.utils.recipe import compare_recipe
            gaps = compare_recipe(_rec)
            # DONNEES DIFFERENTES DE CELLES DE L'ENTRAINEMENT (2026-11-09, R519) : pendant six semaines,
            # cet ecart n'a ete qu'une ligne perdue dans le journal. Il arrete desormais l'execution,
            # sauf si data.on_fingerprint_mismatch vaut « warn » (evaluation croisee voulue).
            from meandre.utils import settings as _st
            _data_gaps = [g for g in gaps if g.startswith("domaine :")]
            if _data_gaps and _st.get("data.on_fingerprint_mismatch") == "error":
                raise RuntimeError("donnees differentes de celles de l'entrainement : " + " ; ".join(_data_gaps) + " (poser data.on_fingerprint_mismatch = warn pour une evaluation croisee voulue)")
            if gaps:
                print(f"[load] AVERTISSEMENT recette : {len(gaps)} ecart(s) entre "
                      f"l'environnement de l'entrainement et celui d'aujourd'hui")
                for _e in gaps[:12]:
                    print(f"       {_e}")
                if len(gaps) > 12:
                    print(f"       ... et {len(gaps) - 12} autre(s)")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            sd = checkpoint["state_dict"]
            # SORTIES DU CHAMP RELUES PAR LEUR NOM (2026-11-07). Un point de reprise recent porte la
            # liste de ses sorties (`spatial_field_names`) ; un plus ancien porte un prefixe de
            # LEGACY_FIELD_ORDER. Les lignes de fc_out, les colonnes des codes latents additifs et de
            # l'entree de la tete de quantiles sont reprises par nom : une sortie retiree est ecartee,
            # une sortie nouvelle est mise a ZERO, donc au MILIEU de ses bornes apres contrainte, pas a
            # la cible de litterature, et identique sur tous les troncons (mesure du 2026-09-03 : les
            # modeles retenus portaient 37 ou 38 sorties pour 42 attendues, et krec, diff_gel,
            # fs_neige et les retards de canopee y etaient des constantes non apprises).
            remap_field_outputs(sd, checkpoint.get("spatial_field_names"), self.spatial_encoder)
            if reset_routing_modulation(sd, _rec):
                print("[load] routage par temps de parcours : la sortie K_musk_hours du point de reprise, apprise sous Muskingum, est remise a zero ; chaque troncon repart de la celerite declaree")

            # Backward compatibility: pad fc1/fc2 if territorial features grew.
            # Use small Kaiming-scaled init (not zeros) so new features have
            # a non-zero gradient signal from the start.
            fc1_key = "spatial_encoder.fc1.weight"
            if fc1_key in sd:
                old_in = sd[fc1_key].shape[1]
                new_in = self.spatial_encoder.fc1.in_features
                if old_in < new_in:
                    delta = new_in - old_in
                    fan_in = new_in  # full input dim after padding
                    std = (2.0 / fan_in) ** 0.5 * 0.1  # Kaiming * 0.1 scale
                    # MEANDRE_REMBOURRAGE_NUL=1 : poids nuls, le modèle chargé reste identique.
                    if settings.get("debug.zero_padding"):
                        std = 0.0
                    # fc1: small random init for new input columns
                    sd[fc1_key] = torch.cat([
                        sd[fc1_key],
                        torch.randn(sd[fc1_key].shape[0], delta, device=device) * std,
                    ], dim=1)
                    # fc2 has a skip connection: hidden + in_dim
                    fc2_key = "spatial_encoder.fc2.weight"
                    if fc2_key in sd:
                        fan_in2 = sd[fc2_key].shape[1] + delta
                        std2 = (2.0 / fan_in2) ** 0.5 * 0.1 if std > 0 else 0.0
                        sd[fc2_key] = torch.cat([
                            sd[fc2_key],
                            torch.randn(sd[fc2_key].shape[0], delta, device=device) * std2,
                        ], dim=1)
                    # Tag layers that received new features for discriminative LR
                    self._padded_layers = {"spatial_encoder.fc1", "spatial_encoder.fc2"}
                elif old_in > new_in:
                    # Features were removed (e.g. depth_to_bedrock_m excluded).
                    # Truncate trailing columns — safe when the removed feature
                    # was constant (zero) so the corresponding weights are ~0.
                    sd[fc1_key] = sd[fc1_key][:, :new_in]
                    fc2_key = "spatial_encoder.fc2.weight"
                    if fc2_key in sd:
                        delta = old_in - new_in
                        sd[fc2_key] = sd[fc2_key][:, :sd[fc2_key].shape[1] - delta]

            # Remove legacy params now handled by SpatialParams
            for legacy_key in ("log_K_musk", "logit_x_musk",
                               "vertical_column.soil.log_k_interflow"):
                sd.pop(legacy_key, None)

            # Drop any key whose shape mismatches the current model (the field
            # outputs are remapped by name above). strict=False ignores missing/unexpected keys but NOT
            # size mismatches → filter them so cross-architecture warm-start works.
            own = self.state_dict()

            mism = [k for k, v in sd.items() if k in own and own[k].shape != v.shape]
            if mism:
                print(f"[load] {len(mism)} clés de forme incompatible ignorées "
                      f"(warm-start cross-archi) : {mism[:4]}{'...' if len(mism) > 4 else ''}", flush=True)
                for k in mism:
                    sd.pop(k)

            self.load_state_dict(sd, strict=False)
        else:
            # Legacy checkpoint: raw state_dict
            self.load_state_dict(checkpoint, strict=False)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, **kwargs
    ) -> "HydroModel":
        """Reconstruct a HydroModel instance from a checkpoint.

        If the checkpoint contains ``init_kwargs`` (saved by newer ``save()``),
        the model is fully self-contained and no extra kwargs are needed.
        Any explicit ``**kwargs`` override the stored values.
        """
        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, dict) and "init_kwargs" in checkpoint:
            stored = drop_obsolete_init_kwargs(checkpoint["init_kwargs"])
            stored.update(kwargs)  # caller overrides win
            model = cls(**stored)
        else:
            model = cls(**kwargs)
        model.load(path)
        return model
