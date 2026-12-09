"""Banc de la colonne à nappe (plan du 2026-12-07, étapes 3 et 4) : un bassin jaugé de la province = un versant à deux positions, hors pilote.

Propriétés physiques, sans paramètre libre par bassin :
- rétention et conductivité de la matrice tirées de la texture de PHYSITEL par les relations de Cosby et al. (1984) telles que CLM les emploie (Oleson et al. 2013) : theta_s = 0,489 - 0,00126 %sable, psi_s = 10 x 10^(1,88 - 0,0131 %sable) mm, b = 2,91 + 0,159 %argile, K_s = 0,0070556 x 10^(-0,884 + 0,0153 %sable) mm/s ; van Genuchten par alpha = 1 / psi_s, n = 1 + 1 / b ;
- profondeur du profil : profondeur du roc (médiane des cellules) ; profondeur des racines selon le couvert ;
- part du bas de versant : part des cellules d'indice topographique du LiDAR au-dessus de 10 ; longueur de versant du GRHQ ; pente de PHYSITEL ;
- conductivité latérale = K_s fois une anisotropie commune ; longueur de décroissance de la conductivité de Fan et al. (2013), 120 / (1 + 150 pente) m, fois un facteur commun ; macropores = K_s fois un facteur commun ;
- roc fracturé sous le dépôt, sur `--rock-thickness` mètres (30 par défaut, les trente à soixante premiers mètres des essais de puits des PACES), conductivité de départ 1e-6 m/s (médianes des PACES de 2e-7 à 1,5e-5 m/s) et porosité des fractures de départ 0,01, communes ;
- surface de la rivière sous le sol de la berge : profondeur du chenal à pleins bords, moyenne des tronçons du bassin (Bieger et al. 2015), si les entrées la portent ;
- surfaces d'eau et imperméables : la pluie y va à la rivière, l'eau libre évapore au taux potentiel ;
- routage : hydrogramme gamma de forme fixe, délai moyen a (A / 100 km²)^b (1 + c part de lac), a, b, c communs.
Paramètres communs appris (étape 3) : anisotropie, macropores, décroissance, conductivité et porosité du roc, échelle de la part saturée, coefficient cultural, a, b, c.
MLP communs, optionnels (étape 4), chacun initialisé sur la loi qu'il remplace : `hydraulic` (corrections bornées de alpha, n, theta_s, conductivités latérale et des macropores, selon texture, roc, pente, couvert, indice topographique) ; `saturation` (part saturée, décroissante en profondeur de nappe, selon l'indice topographique, les milieux humides et la pente) ; `stress` (réduction de la transpiration, décroissante en succion, selon le couvert et la texture).
Entraînement : gradient sur 2001-2018 entière, état de départ après deux passages de l'année 2000, perte reconditionnée sur 2003-2018 ; jugement sur 2019-2021 par la fonction du pilote ; plis spatiaux par groupes de bassins indépendants.
Usage : python fit_hillslope.py <bassins-quebec.npz> <dossier> <itérations> [--mlp hydraulic,saturation,stress] [--fold k --folds n]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learned-column"))
from fit_basins import training_loss, validation_table
from meandre.vertical.hillslope_column import _interp, HillslopeColumn, HillslopeConfig, HillslopeParams, HillslopeState
from meandre.vertical.topmodel_saturation import TopmodelSaturation, TwiDistribution

ROOT_DEPTH_M = {"f_forest": 1.0, "f_agriculture": 0.6, "f_wetland": 0.3, "f_urban": 0.3}  # profondeur effective des racines par couvert (Canadell et al. 1996, Jackson et al. 1996, ordre de grandeur)
KERNEL_DAYS = 60
GAMMA_SHAPE = 2.5
CHUNK_DAYS = 365
MLP_INPUTS = ["f_sand", "f_silt", "f_clay", "depth_to_bedrock_m", "slope", "f_forest", "f_agriculture", "f_wetland", "f_urban", "f_water", "twi_moyenne", "twi_part_sup_10", "twi_q90", "hillslope_length_m"]
SAT_KNOTS_M = (0.0, 0.25, 0.5, 1.0, 2.0)
STRESS_KNOTS = (math.log(1.0), math.log(10.0), math.log(100.0))


def mlp(n_in, n_out, hidden=32):
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def smooth_ramp(x, knot, width=0.1):
    """Rampe lisse nulle en x = 0... à gauche du noeud, de pente 1 à droite, et nulle en x = 0 exactement."""
    return width * (nn.functional.softplus((x - knot) / width) - nn.functional.softplus(torch.as_tensor(-knot / width, dtype=x.dtype)))


class BasinHillslope(nn.Module):
    chunk_days = CHUNK_DAYS
    kisch = False
    retention = None  # (theta_s, alpha 1/m, n) imposés à tous les bassins ; absent, Cosby
    retention_below_roots = False
    surface_depth_m = 0.0  # épaisseur de l'horizon de surface mince, m ; 0, pas d'horizon, voir --surface
    surface_exponent = 8.0  # exposant b de la part ruisselée (s / s_sat)^b de l'horizon de surface
    learn_surface = False  # épaisseur de l'horizon apprise (commune, plage 2 à 30 cm), attachée à la réponse observée aux orages, voir --learn-surface
    root_kv_factor = 1.0  # facteur sur la conductivité verticale qui vide la zone racinaire vers le profil (matrice et macropores), voir --root-kv-factor
    shallow = False  # conductivité de l'aquifère qui décroît avec la profondeur, voir --shallow
    aquifer = None  # base de la zone saturée de Boussinesq, "bedrock" ou "channel" ; absent, tables de van Genuchten
    tranches = None  # (parts de surface, largeurs relatives) des positions tirées de l'indice topographique, voir --tranches ; absent, deux positions
    topmodel = None  # part saturée de TOPMODEL généralisé tirée de l'indice topographique du bassin, voir --topmodel
    hand = None  # géométrie mesurée du versant (classes de distance au cours d'eau, hauteur au-dessus du cours d'eau), voir --hand
    porosity_suction_m = 0.0  # succion (m) à laquelle la porosité de drainage de la zone saturée se lit sur la rétention du bassin ; 0, porosité apprise, voir --porosity-from-retention
    lateral_scheme = "sweep"  # schéma de l'écoulement latéral de la zone saturée de Boussinesq, voir --lateral-scheme

    def __init__(self, attributes: dict, mlps: set, rock_thickness_m: float):
        super().__init__()
        self.a = attributes
        self.mlps = mlps
        self.rock_thickness_m = rock_thickness_m
        self.log_rock_k = nn.Parameter(torch.tensor(math.log(1e-6 * 86400.0)))
        self.log_rock_porosity = nn.Parameter(torch.tensor(math.log(0.01)))
        x = torch.stack([torch.log(attributes[c]) if c in ("depth_to_bedrock_m", "hillslope_length_m") else attributes[c] for c in MLP_INPUTS], 1)
        self.register_buffer("x", (x - x.mean(0)) / x.std(0).clamp(min=1e-6))
        self.log_anisotropy = nn.Parameter(torch.tensor(math.log(100.0)))
        self.log_macropore = nn.Parameter(torch.tensor(0.0))
        self.log_decay = nn.Parameter(torch.tensor(0.0))
        self.log_sat_scale = nn.Parameter(torch.tensor(math.log(0.3)))
        self.kc_raw = nn.Parameter(torch.tensor(0.0))
        self.log_lag = nn.Parameter(torch.tensor(math.log(1.0)))
        self.lag_exponent = nn.Parameter(torch.tensor(0.3))
        self.lake_lag = nn.Parameter(torch.tensor(2.0))
        self.log_stress_psi50 = nn.Parameter(torch.tensor(math.log(150.0)))  # point de demi-stress commun (m de succion), que le MLP module d'un bassin à l'autre
        self.log_stress_shape = nn.Parameter(torch.tensor(math.log(3.0)))
        n_in = len(MLP_INPUTS)
        self.log_aquifer_porosity = nn.Parameter(torch.tensor(math.log(0.02)))  # porosité de drainage effective commune, sous les corrections du MLP ; 0,01 à 0,03 d'après les récessions, les couples et la baisse des puits
        self.log_shallow_k = nn.Parameter(torch.tensor(math.log(3.6e-4 * 86400.0)))  # conductivité supplémentaire du sol perméable sous les racines (m/j), active avec --shallow
        self.log_shallow_decay = nn.Parameter(torch.tensor(math.log(0.3)))  # longueur de décroissance de cette conductivité sous les racines (m)
        self.log_surface_depth = nn.Parameter(torch.tensor(math.log(0.1)))  # épaisseur de l'horizon de surface (m), apprise avec --learn-surface
        self.log_aquifer_k = nn.Parameter(torch.tensor(math.log(3.6e-4 * 86400.0)))  # conductivité effective commune (m/j) ; 3,6e-4 m/s d'après la loi de Brutsaert et Nieber
        if "hydraulic" in mlps:
            self.hydraulic = mlp(n_in, 7)
        if "saturation" in mlps:
            self.saturation = mlp(n_in, len(SAT_KNOTS_M))
        if "stress" in mlps:
            self.stress = mlp(n_in, 2 + len(STRESS_KNOTS))

    def kc(self):
        return 0.6 + 0.8 * torch.sigmoid(self.kc_raw)  # coefficient cultural de 0,6 à 1,4, 1,0 au départ

    def params(self):
        a = self.a
        sand, clay = 100.0 * a["f_sand"], 100.0 * a["f_clay"]
        thetas = 0.489 - 0.00126 * sand
        psis_m = 10.0 * 10.0 ** (1.88 - 0.0131 * sand) / 1000.0
        b = 2.91 + 0.159 * clay
        ks = 0.0070556 * 10.0 ** (-0.884 + 0.0153 * sand) * 86.4  # m/j
        alpha, n_vg = 1.0 / psis_m, 1.0 + 1.0 / b
        root_material = {}
        if self.retention is not None:  # courbe d'un matériau mesuré, la même pour tous les bassins (épreuve de la prémisse, pas un calage)
            if self.retention_below_roots:  # la zone racinaire garde le sol de surface de Cosby
                root_material = dict(root_thetas=thetas, root_theta_r=torch.zeros_like(thetas), root_alpha=alpha, root_n=n_vg, root_ks_vertical=ks)
            thetas, alpha, n_vg = (torch.full_like(thetas, v) for v in self.retention)
        ks_lat = ks * torch.exp(self.log_anisotropy)
        ks_mac = ks * torch.exp(self.log_macropore)
        h = None
        if "hydraulic" in self.mlps:
            h = torch.tanh(self.hydraulic(self.x))
            alpha = alpha * torch.exp(h[:, 0] * math.log(50.0))  # jusqu'au till de la banque de matériaux d'Essi (α 0,14 m⁻¹, contre 4 à 21 pour Cosby)
            n_vg = 1.0 + (n_vg - 1.0) * torch.exp(h[:, 1] * math.log(10.0))  # jusqu'au till (n 2,1 à 2,2, contre 1,12 à 1,30 pour Cosby)
            thetas = (thetas + 0.1 * h[:, 2]).clamp(0.2, 0.6)
            ks_lat = ks_lat * torch.exp(h[:, 3] * math.log(30.0))
            ks_mac = ks_mac * torch.exp(h[:, 4] * math.log(30.0))
        cover = sum(a[c] for c in ROOT_DEPTH_M)
        root = sum(a[c] * d for c, d in ROOT_DEPTH_M.items()) / cover.clamp(min=1e-6)
        profile = torch.maximum(a["depth_to_bedrock_m"], root + 0.5)
        decay = 120.0 / (1.0 + 150.0 * a["slope"]) * torch.exp(self.log_decay)
        length, elevation, channel = a["hillslope_length_m"], None, a.get("channel_depth_m")
        if self.hand is not None:  # positions = classes de distance au cours d'eau ; cote = hauteur moyenne au-dessus du cours d'eau, la rivière à la cote 0
            fraction = self.hand["fraction"]
            width = fraction / self.hand["span_m"]
            length, elevation, channel = self.hand["span_m"].sum(1), self.hand["elevation_m"], None
            two = lambda v: v[:, None].repeat(1, fraction.shape[1])
        elif self.tranches is None:
            lower = a["twi_part_sup_10"].clamp(0.05, 0.5)
            fraction, width = torch.stack([lower, 1.0 - lower], 1), None
            two = lambda v: torch.stack([v, v], 1)
        else:
            fraction, width = self.tranches
            two = lambda v: v[:, None].repeat(1, fraction.shape[1])
        rock = {}
        if self.rock_thickness_m > 0:
            ones = torch.ones_like(thetas)
            rock = dict(rock_thickness_m=two(self.rock_thickness_m * ones), rock_porosity=two(torch.exp(self.log_rock_porosity).clamp(1e-3, 0.1) * ones), rock_ks=two(torch.exp(self.log_rock_k) * ones))
        if self.aquifer is not None:  # zone saturée de Boussinesq, porosité et conductivité effectives tirées des récessions et des couples puits-station
            base_mode = self.aquifer
            if base_mode == "channel":  # base de l'aquifère au niveau de la rivière : seule l'eau au-dessus du lit s'écoule
                profile = root + a["channel_depth_m"].clamp(min=0.5)
            rock = {}
            log_phi = self.log_aquifer_porosity * torch.ones_like(thetas)
            log_k = self.log_aquifer_k * torch.ones_like(thetas)
            if h is not None:  # corrections par tronçon selon les attributs, d'un facteur 10 au plus pour la porosité et 30 pour la conductivité
                log_phi = log_phi + h[:, 5] * math.log(10.0)
                log_k = log_k + h[:, 6] * math.log(30.0)
            # Plages : porosité de drainage 0,002 à 0,3 (tills compacts de la banque de matériaux à sables) ; conductivité 1e-7 à 1e-2 m/s (till compact à gravier, Forsmark et Sleepers River pour le till)
            phi = torch.exp(log_phi)
            if self.porosity_suction_m > 0.0:  # même sol que la zone racinaire : l'eau libérée par une baisse de la nappe est la teneur à saturation moins la teneur à la succion donnée (van Genuchten, teneur résiduelle nulle)
                phi = thetas - thetas * (1.0 + (alpha * self.porosity_suction_m) ** n_vg) ** (-(1.0 - 1.0 / n_vg))
            extra = dict(drainable_porosity=two(phi.clamp(0.002, 0.3)))
            ks_lat = torch.exp(log_k).clamp(1e-7 * 86400.0, 1e-2 * 86400.0)
            decay = None
            if self.shallow:  # sol perméable au-dessus du till : conductivité qui décroît avec la profondeur sous les racines ; plages 1e-6 à 1e-2 m/s et 0,05 à 3 m
                extra["ks_shallow"] = two(torch.exp(self.log_shallow_k).clamp(1e-6 * 86400.0, 1e-2 * 86400.0) * torch.ones_like(thetas))
                extra["shallow_decay_m"] = two(torch.exp(self.log_shallow_decay).clamp(0.05, 3.0) * torch.ones_like(thetas))
        else:
            extra = {}
        if self.root_kv_factor != 1.0:  # passage de la zone racinaire au profil limité par un till compacté sous les racines : l'eau se perche et déborde (remplissage-débordement sur till, Detty et McGuire 2010)
            assert not root_material, "--root-kv-factor et --retention --below-roots ensemble : non prévu"
            root_material = dict(root_thetas=thetas, root_theta_r=torch.zeros_like(thetas), root_alpha=alpha, root_n=n_vg, root_ks_vertical=ks * self.root_kv_factor)
            ks_mac = ks_mac * self.root_kv_factor
        if self.surface_depth_m > 0.0:
            depth_s = torch.exp(self.log_surface_depth).clamp(0.02, 0.3) if self.learn_surface else torch.tensor(self.surface_depth_m, dtype=fraction.dtype)
            extra = dict(extra, surface_depth_m=depth_s * torch.ones_like(fraction))
        return HillslopeParams(fraction=fraction, width=width, elevation_m=elevation, length_m=length, slope=a["slope"], root_depth_m=two(root), profile_depth_m=two(profile), thetas=two(thetas), theta_r=two(torch.zeros_like(thetas)), alpha=two(alpha), n=two(n_vg), ks_vertical=two(ks), ks_lateral=two(ks_lat), decay_length_m=None if decay is None else two(decay), ks_macropore=two(ks_mac), channel_depth_m=channel, **{k: two(v) for k, v in root_material.items()}, **extra, **rock)

    def saturated_fraction_law(self, p=None):
        if self.hand is not None:  # part des cellules de la position dont la hauteur au-dessus du cours d'eau est sous la cote de la nappe : aucune loi, aucun paramètre
            knots, cdf, ground = self.hand["hand_knots_m"], self.hand["cdf"], self.hand["elevation_m"]
            xp = knots[None, :].expand(cdf.shape[0] * cdf.shape[1], -1)

            def law(depth):
                level = (ground - depth).reshape(-1)
                return _interp(level, xp, cdf.reshape(-1, cdf.shape[2])).reshape(depth.shape)
            return law
        if self.topmodel is not None:  # remplissage moyen de la zone saturée sur le versant, puis la part saturée du bassin occupe d'abord la position de la rivière, où l'indice est le plus fort
            p = p if p is not None else self.params()
            base, w = p.profile_depth_m, p.fraction

            def law(depth):
                fill = (torch.clamp(1.0 - depth / base, 0.0, 1.0) * w).sum(1)
                f = self.topmodel.fraction(fill, self.topmodel_min_fill)
                low = torch.clamp(f / w[:, 0], max=1.0)
                high = torch.clamp(f - w[:, 0], min=0.0) / w[:, 1]
                return torch.stack([low, high], 1)
            return law
        if "saturation" not in self.mlps:
            scale = torch.exp(self.log_sat_scale)
            return lambda depth: torch.exp(-torch.clamp(depth, min=0.0) / scale)
        o = self.saturation(self.x)
        w = torch.cat([torch.exp(o[:, :1] - self.log_sat_scale), nn.functional.softplus(o[:, 1:] - 8.0)], 1)  # pente de départ = inverse de l'échelle commune apprise, le MLP la module par bassin

        def law(depth):
            d = torch.clamp(depth, min=0.0)
            z = sum(w[:, k, None] * (d if k == 0 else smooth_ramp(d, SAT_KNOTS_M[k])) for k in range(len(SAT_KNOTS_M)))
            return torch.exp(-z)
        return law

    def stress_law(self):
        if "stress" not in self.mlps:
            return lambda suction: torch.sigmoid(-torch.exp(self.log_stress_shape) * (torch.log(torch.clamp(suction, min=1e-3)) - self.log_stress_psi50))
        o = self.stress(self.x)
        shape = torch.exp(self.log_stress_shape + torch.tanh(o[:, 0]) * math.log(2.0))
        log_psi50 = self.log_stress_psi50 + torch.tanh(o[:, 1]) * math.log(10.0)
        extra = nn.functional.softplus(o[:, 2:] - 8.0)

        def law(suction):
            ls = torch.log(torch.clamp(suction, min=1e-3))
            z = shape[:, None] * (ls - log_psi50[:, None]) + sum(extra[:, k, None] * smooth_ramp(ls, STRESS_KNOTS[k], 1.0) for k in range(len(STRESS_KNOTS)))
            return torch.sigmoid(-z)
        return law

    def kernel(self):
        area = self.a["area_km2"]
        lag = torch.exp(self.log_lag) * (area / 100.0) ** self.lag_exponent * (1.0 + torch.nn.functional.softplus(self.lake_lag) * self.a["lake_fraction"])
        t = torch.arange(KERNEL_DAYS, dtype=lag.dtype) + 0.5
        theta = lag[:, None] / GAMMA_SHAPE
        logpdf = (GAMMA_SHAPE - 1.0) * torch.log(t[None, :]) - t[None, :] / theta - GAMMA_SHAPE * torch.log(theta)
        return torch.softmax(logpdf, 1)  # (S, K)

    def forward(self, apport, etp, state=None, spinup=None, keep=False, pumping=None, surface_net=None):
        """`pumping` (T, S) : pompage souterrain en mm/j, retiré de la zone saturée par la colonne ; `surface_net` (T, S) : apport net de surface en mm/j (rejets moins prélèvements), ajouté à l'écoulement avant le routage ; `spinup` peut porter un troisième élément, le pompage de la mise en régime."""
        p = self.params()
        column = HillslopeColumn(p, HillslopeConfig(steady_flux_profile=self.kisch, lateral_scheme=self.lateral_scheme, surface_runoff_exponent=self.surface_exponent), saturated_fraction_law=self.saturated_fraction_law(p), stress_law=self.stress_law())
        demand = etp * self.kc()
        if state is None:
            state = column.initial_state(torch.full_like(column.p.fraction, 2.0))
            if spinup is not None:
                with torch.no_grad():
                    for _ in range(2):
                        state, _ = column.run(state, spinup[0], spinup[1] * self.kc(), None if len(spinup) < 3 else spinup[2])
                state = HillslopeState(state.root_water.detach(), state.profile_water.detach(), None if state.profile_flux is None else state.profile_flux.detach(), None if state.surface_water is None else state.surface_water.detach())
        outs = []
        for start in range(0, apport.shape[0], self.chunk_days):
            a, d = apport[start:start + self.chunk_days], demand[start:start + self.chunk_days]
            w_ = None if pumping is None else pumping[start:start + self.chunk_days]

            def chunk(root, profile, flux, surface, a=a, d=d, w_=w_):
                end, o = column.run(HillslopeState(root, profile, flux, surface), a, d, w_, keep_depth=keep)
                return end.root_water, end.profile_water, end.profile_flux, end.surface_water, o

            if torch.is_grad_enabled():
                root, profile, flux, surface, o = checkpoint(chunk, state.root_water, state.profile_water, state.profile_flux, state.surface_water, use_reentrant=False)
            else:
                root, profile, flux, surface, o = chunk(state.root_water, state.profile_water, state.profile_flux, state.surface_water)
            state = HillslopeState(root, profile, flux, surface)
            outs.append(o)
        out = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
        fw = self.a["f_water"] + self.a["impervious"]
        land = out["q_surface"] + out["q_base"]
        runoff = (1.0 - fw) * land + fw * apport - self.a["f_water"] * etp
        if surface_net is not None:
            runoff = runoff + surface_net
        runoff = torch.clamp(runoff, min=0.0)
        kernel = self.kernel()
        padded = torch.cat([runoff.new_zeros(KERNEL_DAYS - 1, runoff.shape[1]), runoff])
        routed = sum(kernel[:, k] * padded[KERNEL_DAYS - 1 - k:KERNEL_DAYS - 1 - k + runoff.shape[0]] for k in range(KERNEL_DAYS))
        return routed, out, state


@torch.no_grad()
def law_summary(model):
    """Médiane sur les bassins de ce que valent les lois apprises, pour voir à chaque itération si un MLP bouge réellement."""
    out = {}
    depth = torch.tensor([0.5, 2.0], dtype=model.x.dtype)
    if model.hand is None:
        sat = model.saturated_fraction_law()(depth[None, :].expand(model.x.shape[0], 2))
        out["part_saturee_0_5m"], out["part_saturee_2m"] = float(sat[:, 0].median()), float(sat[:, 1].median())
    suction = torch.tensor([10.0, 50.0], dtype=model.x.dtype)
    law = model.stress_law()
    st = law(suction[None, :].expand(model.x.shape[0], 2))
    out["stress_10m"], out["stress_50m"] = float(st[:, 0].median()), float(st[:, 1].median())
    if "hydraulic" in model.mlps:
        h = torch.tanh(model.hydraulic(model.x))
        out["mlp_ks_lateral_x"], out["mlp_alpha_x"] = float(torch.exp(h[:, 3] * math.log(30.0)).median()), float(torch.exp(h[:, 0] * math.log(50.0)).median())
    return out


def signature_targets(D, train, to_m3s, folder, ids):
    """Masques et cibles des signatures auxiliaires sur la période d'entraînement. Jours secs : juin à octobre, apport du bassin sous 1 mm la veille, le jour et le lendemain (comme observed_targets.py). Pour chaque station, les jours secs où le débit observé est valide se partagent en bas débits (20 % les plus bas) et hauts débits (20 % les plus hauts) ; le temps de vidange d'une classe est la moyenne de Q sur la moyenne de -dQ/dt, observé et simulé sur les MÊMES jours. Les puits libres des couples puits-station donnent la baisse de nappe médiane par jour sec (cibles-puits.csv), comparée à celle de la position du haut de versant."""
    dates = pd.DatetimeIndex(D["dates"])[train]
    p = D["apport"][train]
    q = D["q_obs"][train] / to_m3s
    n_t, n_s = q.shape
    summer = np.isin(dates.month, [6, 7, 8, 9, 10])
    dry = np.zeros((n_t, n_s), bool)
    dry[1:-1] = (p[:-2] < 1) & (p[1:-1] < 1) & (p[2:] < 1) & summer[1:-1, None]
    x = np.full_like(q, np.nan)
    y = np.full_like(q, np.nan)
    x[1:-1], y[1:-1] = q[1:-1], (q[:-2] - q[2:]) / 2.0
    valid = dry & np.isfinite(x) & np.isfinite(y) & (x > 0)
    low, high = np.zeros_like(valid), np.zeros_like(valid)
    tau_low, tau_high, has_rec = np.full(n_s, np.nan), np.full(n_s, np.nan), np.zeros(n_s, bool)
    for k in range(n_s):
        v = valid[:, k]
        if v.sum() < 50:
            continue
        lo, hi = np.quantile(x[v, k], [0.2, 0.8])
        low[:, k], high[:, k] = v & (x[:, k] <= lo), v & (x[:, k] >= hi)
        yl, yh = y[low[:, k], k].mean(), y[high[:, k], k].mean()
        if yl > 0 and yh > 0:
            tau_low[k], tau_high[k], has_rec[k] = x[low[:, k], k].mean() / yl, x[high[:, k], k].mean() / yh, True
    wells = pd.read_csv(folder / "cibles-puits.csv", dtype={"puits": str}).merge(pd.read_csv(folder / "cibles-couples.csv", dtype={"puits": str})[["puits", "station"]], on="puits")
    drop = wells.groupby("station").baisse_seche_mm_j.mean()
    amplitude = wells.groupby("station").amplitude_m.mean()
    well_amplitude = np.array([amplitude.get(s, np.nan) for s in ids])
    month_index = (dates.year - dates.year[0]) * 12 + dates.month - 1
    full_months = np.flatnonzero(np.bincount(month_index) >= 28)
    full_years = [y for y in range(len(full_months) // 12 + 1) if all(12 * y + m in full_months for m in range(12))]
    well_drop = np.array([drop.get(s, np.nan) for s in ids])
    has_well = np.isfinite(well_drop) & (well_drop > 0)
    t = lambda a: torch.tensor(a)
    print(f"signatures observées (médianes) : vidange bas débits {np.nanmedian(tau_low):.1f} j, hauts débits {np.nanmedian(tau_high):.1f} j, baisse des puits {np.nanmedian(well_drop[has_well]):.1f} mm/j", flush=True)
    return dict(to_m3s=t(to_m3s), low=t(low), high=t(high), dry=t(dry), tau_low=t(tau_low), tau_high=t(tau_high), has_rec=t(has_rec), well_drop=t(well_drop), has_well=t(has_well), well_amplitude=t(well_amplitude), month_index=torch.tensor(np.asarray(month_index), dtype=torch.long), full_years=full_years)


def signature_terms(routed_mm, depth, sig, fit, well_reading="top", share=None, band=0.0):
    """Écarts absolus en logarithme, moyennés sur les stations entraînées : temps de vidange simulé contre observé aux bas et aux hauts débits, baisse de nappe simulée contre observée aux puits. `routed_mm` (T, S) en mm/j, `depth` (T, S, P) en m. `well_reading` : "top", nappe de la position de crête, qui dépend du nombre de positions (un demi-versant à 2, un huitième à 8) ; "mean", nappe moyenne du versant, moyenne des positions pondérée par leur part de surface `share` (S, P), parts égales si absente, indépendante de leur nombre."""
    q = routed_mm
    x = torch.zeros_like(q)
    y = torch.zeros_like(q)
    x[1:-1], y[1:-1] = q[1:-1], (q[:-2] - q[2:]) / 2.0
    out = {}
    rec = sig["has_rec"] & fit
    for name, mask, target in (("bas", sig["low"], sig["tau_low"]), ("haut", sig["high"], sig["tau_high"])):
        m = mask.to(q.dtype)
        # Sommes sur les seules stations retenues : une station sans jour de classe donnerait 0 / 0, dont le gradient empoisonne tout, même écartée ensuite.
        sx, sy = (x * m).sum(0)[rec], (y * m).sum(0)[rec]
        sx = torch.clamp(sx, min=1e-9)
        tau = sx / torch.clamp(sy, min=1e-3 * sx)  # plafond de 1 000 jours quand la récession simulée ne descend pas
        out["sig_vidange_" + name] = (torch.log(tau) - torch.log(target[rec])).abs().mean()
        out["vidange_" + name + "_hors_bande"] = torch.clamp((torch.log(tau) - torch.log(target[rec])).mean().abs() - band, min=0.0)  # biais régional du temps de vidange au-delà de la tolérance d'admissibilité
        out["tau_" + name + "_sim_j"] = float(tau.detach().median())
    wells = sig["has_well"] & fit
    if bool(wells.any()):
        if well_reading == "mean":
            d = depth.mean(-1) if share is None else (depth * share[None]).sum(-1)
        else:
            d = depth[:, :, -1]
        dd = torch.zeros_like(d)
        dd[1:-1] = (d[2:] - d[:-2]) / 2.0 * 1000.0
        drops = []
        for k in torch.nonzero(wells).flatten().tolist():
            days = sig["dry"][:, k]
            drops.append(torch.median(dd[days, k]) if bool(days.any()) else dd.new_tensor(float("nan")))
        drops = torch.clamp(torch.stack(drops), min=0.01)
        out["sig_puits"] = (torch.log(drops) - torch.log(sig["well_drop"][wells])).abs().mean()
        out["baisse_puits_sim_mm_j"] = float(drops.detach().median())
        # Amplitude annuelle de la nappe, définie comme aux puits : écart entre le mois le plus haut et le plus bas, moyenne des années complètes.
        amp_ok = wells & torch.isfinite(sig["well_amplitude"]) & (sig["well_amplitude"] > 0)
        if bool(amp_ok.any()) and sig["full_years"]:
            n_months = int(sig["month_index"].max()) + 1
            total = torch.zeros(n_months, d.shape[1], dtype=d.dtype).index_add(0, sig["month_index"], d)
            count = torch.zeros(n_months, dtype=d.dtype).index_add(0, sig["month_index"], torch.ones(d.shape[0], dtype=d.dtype))
            monthly = total / count[:, None]
            ranges = torch.stack([monthly[12 * y:12 * y + 12].max(0).values - monthly[12 * y:12 * y + 12].min(0).values for y in sig["full_years"]]).mean(0)
            amp = torch.clamp(ranges[amp_ok], min=1e-3)
            out["sig_amplitude"] = (torch.log(amp) - torch.log(sig["well_amplitude"][amp_ok].to(d.dtype))).abs().mean()
            out["amplitude_nappe_sim_m"] = float(amp.detach().median())
        else:
            out["sig_amplitude"] = q.new_tensor(0.0)
    else:
        out["sig_puits"] = q.new_tensor(0.0)
        out["sig_amplitude"] = q.new_tensor(0.0)
    return out


def wet_prior_term(saturated, sig, mapped, fit, floor=0.005, mode="level"):
    """Prior sur la part saturée de temps sec d'été, tirée de la part du bassin cartographiée en milieux humides et en eau libre, sur les stations entraînées où cette part dépasse `floor`. `mode` "level" : écart absolu en logarithme entre la part saturée moyenne des jours secs de juin à octobre et la part cartographiée. `mode` "contrast" : un moins la corrélation, entre bassins, des logarithmes des deux parts ; un bassin plus humide sur la carte doit avoir plus d'aire saturée, sans que la valeur soit imposée. `saturated` (T, S)."""
    dry = sig["dry"].to(saturated.dtype)
    ok = fit & (mapped > floor) & (dry.sum(0) > 0)
    sat = torch.log(torch.clamp((saturated * dry).sum(0)[ok] / dry.sum(0)[ok], min=1e-4))
    ref = torch.log(mapped[ok]).to(saturated.dtype)
    gap = sat - ref
    a, b = sat - sat.mean(), ref - ref.mean()
    r = (a * b).sum() / torch.sqrt(torch.clamp((a * a).sum() * (b * b).sum(), min=1e-12))
    term = gap.abs().mean() if mode == "level" else 1.0 - r
    return {"prior_humide": term, "part_saturee_seche_sur_cartographiee": float(torch.exp(gap.detach().median())), "correlation_sature_carte": float(r.detach())}


def well_series_targets(path, dates, train, ids, min_days=365):
    """Profondeurs journalières observées des puits libres couplés à une station (build_wells.py), sur la période d'entraînement ; un couple n'est gardé qu'avec au moins `min_days` jours mesurés sur la période."""
    z = np.load(path, allow_pickle=True)
    assert (pd.DatetimeIndex(z["dates"]) == dates).all(), "dates des puits différentes de celles des entrées"
    row = {s_: i for i, s_ in enumerate(ids)}
    depth = z["depth_m"][train]
    keep = [j for j, s_ in enumerate(z["stations"]) if str(s_) in row and np.isfinite(depth[:, j]).sum() >= min_days]
    obs = torch.tensor(depth[:, keep].astype(np.float64))
    print(f"puits en série : {len(keep)} couples puits-station d'au moins {min_days} jours mesurés sur la période", flush=True)
    return dict(obs=obs, valid=torch.isfinite(obs), station=torch.tensor([row[str(z["stations"][j])] for j in keep], dtype=torch.long))


def well_series_term(depth, share, ws, fit, lag=7):
    """Fluctuations de la nappe aux puits, séries centrées-réduites : la profondeur simulée, moyenne du versant pondérée par les parts de surface des positions, et la profondeur observée au puits sont chacune ramenées à moyenne nulle et écart-type un sur les jours mesurés, si bien que ni le niveau ni l'amplitude en mètres n'entrent (un puits est un point du versant). Le terme compare leurs variations sur `lag` jours : moyenne de l'écart absolu entre variation simulée et observée, rapportée à la variation observée absolue moyenne. La série entière est dominée par le cycle saisonnier, que tout calage rend (corrélation de 0,49 à 0,55 pour cinq calages très différents, mesuré le 2026-12-08) ; les variations sur une semaine portent les montées après recharge et les baisses de temps sec, à l'échelle de l'amplitude saisonnière. Moyenne sur les couples des stations entraînées. `depth` (T, S, P), `share` (S, P)."""
    sim = (depth * share[None]).sum(-1)[:, ws["station"]]
    valid = ws["valid"]
    m = valid.to(sim.dtype)
    n = m.sum(0)
    obs = torch.where(valid, ws["obs"].to(sim.dtype), torch.zeros_like(sim))

    def standardize(x):
        c = (x - (x * m).sum(0) / n) * m
        return c / torch.sqrt(torch.clamp((c * c).sum(0) / n, min=1e-12))

    zs, zo = standardize(sim), standardize(obs)
    r = (zs * zo).sum(0) / n
    pair = (valid[lag:] & valid[:-lag]).to(sim.dtype)
    ds, do = (zs[lag:] - zs[:-lag]) * pair, (zo[lag:] - zo[:-lag]) * pair
    gap = (ds - do).abs().sum(0) / torch.clamp(do.abs().sum(0), min=1e-9)
    flash = torch.sqrt(torch.clamp((ds * ds).sum(0), min=1e-12) / torch.clamp((do * do).sum(0), min=1e-12))
    r_d = (ds * do).sum(0) / torch.sqrt(torch.clamp((ds * ds).sum(0) * (do * do).sum(0), min=1e-12))
    use = fit[ws["station"]] & (pair.sum(0) > 100)
    return {"sig_puits_forme": gap[use].mean(), "correlation_puits": float(r[use].detach().median()), "puits_variations_sim_sur_obs": float(flash[use].detach().median()), "correlation_variations_puits": float(r_d[use].detach().median()), "n_puits_forme": int(use.sum())}


def storm_targets(D, train, to_m3s, ids, min_rain=10.0, dry_before=2.0, min_station_events=8):
    """Orages d'été observés sur la période donnée, définition de l'analyse de la réponse aux orages : jour d'apport d'au moins `min_rain` mm, de juin à octobre, les trois jours précédents totalisant au plus `dry_before` mm ; pluie de l'épisode = apport des 7 jours ; part ruisselée = somme sur 7 jours du débit au-dessus de celui de la veille, rapportée à cette pluie. Chaque épisode porte sa classe de pluie (10-20, 20-35, 35-55, plus de 55 mm) et son humidité préalable (débit observé de la veille sous ou au-dessus de sa médiane sur les épisodes de la station). Une station entre dans le terme par station avec au moins `min_station_events` épisodes."""
    dates = pd.DatetimeIndex(D["dates"])[train]
    p = D["apport"][train].astype(float)
    q = D["q_obs"][train] / to_m3s
    n_t, n_s = q.shape
    month = dates.month.to_numpy()
    rows = []
    for k in range(n_s):
        for t in range(3, n_t - 7):
            if month[t] < 6 or month[t] > 10 or not (p[t, k] >= min_rain) or p[t - 3:t, k].sum() > dry_before:
                continue
            if not np.isfinite(q[t - 1:t + 7, k]).all() or q[t - 1, k] <= 0:
                continue
            pw = p[t:t + 7, k].sum()
            rows.append((k, t, pw, np.clip(q[t:t + 7, k] - q[t - 1, k], 0, None).sum() / pw, q[t - 1, k]))
    ev = pd.DataFrame(rows, columns=["station", "t", "pw", "co", "wo"])
    ev["rain_class"] = np.digitize(ev.pw, [20.0, 35.0, 55.0])
    ev["wet"] = (ev.wo > ev.groupby("station").wo.transform("median")).astype(int)
    count = ev.groupby("station").co.size()
    by_station = torch.zeros(n_s, dtype=torch.bool)
    by_station[torch.tensor(count[count >= min_station_events].index.to_numpy(), dtype=torch.long)] = True
    t = lambda a, dt=None: torch.tensor(np.asarray(a), dtype=dt)
    print(f"orages : {len(ev)} épisodes, {ev.station.nunique()} stations, dont {int(by_station.sum())} avec au moins {min_station_events} épisodes ; part ruisselée observée médiane par classe de pluie " + " ".join(f"{v:.3f}" for v in ev.groupby("rain_class").co.median()), flush=True)
    return dict(station=t(ev.station.to_numpy(), torch.long), t=t(ev.t.to_numpy(), torch.long), pw=t(ev.pw.to_numpy()), co=t(ev.co.to_numpy()), pool=t((ev.rain_class * 2 + ev.wet).to_numpy(), torch.long), by_station=by_station, n_stations=n_s)


def storm_term(routed_mm, st, fit, floor=1e-3, band=0.0):
    """Réponse aux orages simulée contre observée, aux mêmes jours, sur les stations entraînées. Par épisode, écart des logarithmes des parts ruisselées simulée et observée, toutes deux relevées à `floor` (une réponse sous un millième de la pluie n'est pas mesurable). La moyenne de ces écarts est le logarithme du rapport des moyennes géométriques, que ne dominent pas les quelques épisodes où le débit observé dépasse la pluie du bassin (orage manqué par le forçage : part observée de 2,2 et 2,4 en 2002 et 2003). Deux termes, valeur absolue de cette moyenne, à parts égales : (1) sur chacune des huit cases régionales, classe de pluie croisée avec l'humidité préalable, qui portent la forme de la réponse ; (2) sur chaque station d'au moins huit épisodes, qui porte son niveau d'un bassin à l'autre. `routed_mm` (T, S) en mm/j."""
    q = routed_mm
    lag = torch.arange(8)
    window = q[(st["t"][:, None] - 1 + lag[None, :]), st["station"][:, None]]
    cs = torch.clamp(window[:, 1:] - window[:, :1], min=0.0).sum(1) / st["pw"].to(q.dtype)
    gap = torch.log(torch.clamp(cs, min=floor)) - torch.log(torch.clamp(st["co"].to(q.dtype), min=floor))
    use = fit[st["station"]].to(q.dtype)

    def mean_gap(index, size):
        total = torch.zeros(size, dtype=q.dtype).index_add(0, index, gap * use)
        n = torch.zeros(size, dtype=q.dtype).index_add(0, index, use)
        return total / torch.clamp(n, min=1.0), n

    cell, n_cell = mean_gap(st["pool"], 8)
    regional = cell[n_cell >= 8].abs()
    by_station, _ = mean_gap(st["station"], st["n_stations"])
    station = by_station[fit & st["by_station"]].abs()
    out = {"sig_orages": 0.5 * (regional.mean() + station.mean()), "orages_ecart_regional": float(regional.mean().detach()), "orages_ecart_station": float(station.mean().detach())}
    out["orages_hors_bande"] = torch.clamp(regional - band, min=0.0).mean()  # part de l'écart de chaque case régionale qui dépasse la tolérance d'admissibilité
    by_class, n_class = mean_gap(st["pool"] // 2, 4)
    for c in range(4):
        if float(n_class[c]) > 0:
            out[f"orages_rapport_c{c}"] = float(torch.exp(by_class[c]).detach())
    by_wet, _ = mean_gap(st["pool"] % 2, 2)
    out["orages_rapport_sec"], out["orages_rapport_humide"] = float(torch.exp(by_wet[0]).detach()), float(torch.exp(by_wet[1]).detach())
    return out


def independent_folds(W, n_folds, seed=2026):
    share = (W > 0).float() @ (W > 0).float().T > 0
    n = W.shape[0]
    group = list(range(n))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for i in range(n):
        for j in range(n):
            if share[i, j]:
                group[root(i)] = root(j)
    roots = sorted({root(i) for i in range(n)})
    sizes = {r: sum(root(i) == r for i in range(n)) for r in roots}
    load = [0] * n_folds
    assigned = {}
    for r in sorted(np.random.default_rng(seed).permutation(roots).tolist(), key=lambda r: -sizes[r]):
        k = int(np.argmin(load))
        assigned[r] = k
        load[k] += sizes[r]
    return np.array([assigned[root(i)] for i in range(n)]), len(roots), load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("out")
    ap.add_argument("iterations", type=int)
    ap.add_argument("--mlp", default="")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)  # graine de l initialisation des MLP ; les plis restent ceux de la graine 2026
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lr-mlp", type=float, default=3e-3)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--dtype", default="float64")  # en simple précision, le zéro sur la grille rend des gradients infinis une fois le roc ajouté ; la double est aussi plus rapide (mesuré le 2026-12-07)
    ap.add_argument("--rock-thickness", type=float, default=30.0)
    ap.add_argument("--init-decay", type=float, default=1.0)  # multiplicateur de départ de la longueur de décroissance de K avec la profondeur (Fan et al. 2013)
    ap.add_argument("--init-anisotropy", type=float, default=100.0)
    ap.add_argument("--init-macropore", type=float, default=1.0)
    ap.add_argument("--init-rock-k", type=float, default=1e-6)  # conductivité de départ du roc fracturé, m/s ; 1e-5 à l'interface till-roc de Forsmark (Johansson 2008)
    ap.add_argument("--prefix", default="")  # sonde : ne garder que les stations dont l'identifiant commence ainsi (slso:)
    ap.add_argument("--train-start", default="2001-01-01")
    ap.add_argument("--train-end", default="2018-12-31")
    ap.add_argument("--score-start", default="2003-01-01")
    ap.add_argument("--retention", default="")  # theta_s,alpha,n d'un matériau mesuré imposé à tous les bassins, par exemple 0.3168,0.1416,2.0898 (till non compacté, banque de matériaux d'Essi)
    ap.add_argument("--below-roots", action="store_true")  # --retention sous la zone racinaire seulement, qui garde le sol de surface de Cosby
    ap.add_argument("--aquifer", default="")  # porosité de départ,conductivité de départ m/s,base (bedrock ou channel) de la zone saturée de Boussinesq, par exemple 0.02,3.6e-4,bedrock ; porosité et conductivité sont ensuite apprises
    ap.add_argument("--w-signatures", type=float, default=0.0)  # poids des signatures auxiliaires dans la perte : temps de vidange aux bas et hauts débits des jours secs, baisse de nappe des puits libres par jour sec
    ap.add_argument("--w-sig-terms", default="1,1,1")  # poids relatifs des signatures (vidange aux bas débits, vidange aux hauts débits, baisse des puits par jour sec, puis en option amplitude annuelle de la nappe aux puits, 0 par défaut), pour les éprouver une à une
    ap.add_argument("--root-kv-factor", type=float, default=1.0)  # facteur sur la conductivité verticale (matrice et macropores) qui vide la zone racinaire vers le profil ; 1, sol de surface de Cosby ; sous 1, till compacté sous les racines (1e-8 à 1e-6 m/s contre environ 3e-6 pour Cosby)
    ap.add_argument("--surface", default="")  # "épaisseur m,exposant b" d'un horizon de surface mince au-dessus de la zone racinaire, par exemple 0.05,8 ; vide, pas d'horizon
    ap.add_argument("--well-reading", default="top", choices=["top", "mean"])  # nappe comparée aux puits : position de crête (dépend du nombre de positions) ou moyenne du versant pondérée par les parts de surface
    ap.add_argument("--wet-prior-mode", default="level", choices=["level", "contrast"])  # prior des milieux humides : écart en valeur, ou contraste entre bassins (corrélation des logarithmes)
    ap.add_argument("--w-wells-shape", type=float, default=0.0)  # poids des fluctuations de la nappe aux puits, séries centrées-réduites (écart des variations sur 7 jours)
    ap.add_argument("--wells-series", default="")  # <puits-series.npz> de build_wells.py, requis par --w-wells-shape
    ap.add_argument("--w-wet-prior", type=float, default=0.0)  # poids du prior sur la part saturée de temps sec d'été, tirée de la part cartographiée en milieux humides et en eau libre
    ap.add_argument("--porosity-from-retention", type=float, default=0.0)  # succion en m, par exemple 1 : porosité de drainage de la zone saturée lue sur la rétention apprise de chaque bassin au lieu d'un paramètre libre
    ap.add_argument("--learn-surface", action="store_true")  # épaisseur de l'horizon de surface apprise, départ à la valeur de --surface
    ap.add_argument("--withdrawals", default="")  # <prelevements-bassins.npz> : pompage souterrain retiré de la zone saturée et apport net de surface ajouté au débit, en mm/j par bassin
    ap.add_argument("--w-band", type=float, default=0.0)  # poids de la barrière d'admissibilité : part des écarts régionaux (cases d'orage, temps de vidange des bas et des hauts débits) qui dépasse la tolérance ; nulle dans la tolérance
    ap.add_argument("--band-tolerance", type=float, default=1.5)  # tolérance d'admissibilité, rapport simulé sur observé
    ap.add_argument("--w-storms", type=float, default=0.0)  # poids de la réponse observée aux orages d'été (part ruisselée par classe de pluie et humidité préalable, écart absolu en logarithme) dans la perte
    ap.add_argument("--w-flow", type=float, default=1.0)  # poids de la perte sur le débit ; 0 pour demander si la structure atteint les signatures seules
    ap.add_argument("--init-lag", type=float, default=1.0)  # délai de départ du noyau de routage, jours pour un bassin de 100 km²
    ap.add_argument("--init-lake-lag", type=float, default=2.0)  # allongement de départ du délai par la fraction de lacs (avant softplus)
    ap.add_argument("--freeze-routing", action="store_true")  # délai, exposant et lacs gardés à leur valeur de départ
    ap.add_argument("--shallow", default="")  # conductivité de départ m/s,longueur de décroissance de départ m du sol perméable au-dessus du till, ajoutée à l'aquifère de Boussinesq ; toutes deux apprises
    ap.add_argument("--init-sat-scale", type=float, default=0.3)  # profondeur de nappe (m) à laquelle la part saturée tombe à 1/e
    ap.add_argument("--freeze-sat-scale", action="store_true")  # garder cette échelle à sa valeur de départ
    ap.add_argument("--grad-detail", action="store_true")  # norme du gradient de chaque paramètre au journal
    ap.add_argument("--kisch", action="store_true")  # profil de Kisch sous le flux du profil au lieu de l'équilibre hydrostatique
    ap.add_argument("--topmodel", default="")  # "<twi-bassins.npz>,<n>" : part saturée de TOPMODEL généralisé (transmissivité en puissance n du déficit) au lieu de exp(-d / e) ; n = 1 / (2 - b), b l'exposant de récession
    ap.add_argument("--tranche-shares", default="")  # parts d'aire des tranches de la rivière à la crête, par exemple fines près de la rivière ; défaut, parts égales
    ap.add_argument("--resume", default="")  # modele-itNNNN.pt d'un entraînement de mêmes réglages
    ap.add_argument("--tranche-exclude-wet", action="store_true")  # retirer de la distribution de l'indice la part du bassin en eau libre et milieux humides (queue haute)
    ap.add_argument("--covered-by", default="")  # <twi-bassins.npz> : ne garder que les bassins couverts par l'indice topographique, pour comparer les variantes sur les mêmes stations
    ap.add_argument("--tranches", default="")  # "<twi-bassins.npz>,<N>" : N positions d'aires égales, de largeur tirée de la distribution de l'indice topographique du bassin (versant convergent) ; zone saturée de Boussinesq seulement
    ap.add_argument("--hand", default="")  # <hand-bassins.npz> de hand_basins.py : positions = classes de distance au cours d'eau, cote = hauteur moyenne au-dessus du cours d'eau, part saturée = part des cellules sous la nappe ; zone saturée de Boussinesq, schéma implicite
    ap.add_argument("--positions", type=int, default=0)  # N positions d'aires égales sur un versant plan de largeur uniforme, de la rivière à la crête ; 0, les deux positions d'origine
    ap.add_argument("--position-ratio", type=float, default=1.0)  # raison géométrique des parts d'aire de --positions, de la rivière à la crête ; 1, parts égales
    ap.add_argument("--lateral-scheme", default="sweep")  # "implicit" : toutes les positions de la zone saturée résolues ensemble (le balayage ne converge pas avec le nombre de positions au pas d'un jour)
    ap.add_argument("--topmodel-min-fill", type=float, default=1e-4)  # remplissage sous lequel la part saturée est prise à ce remplissage (logarithme de zéro)
    ap.add_argument("--train-only", default="")  # noms de paramètres communs séparés par des virgules, par exemple log_aquifer_k,log_aquifer_porosity : eux seuls apprennent (étape 3 du plan de nuit du 2026-12-08, aquifère calé sur ses seules cibles)
    ap.add_argument("--chunk-days", type=int, default=CHUNK_DAYS)  # longueur des tronçons recalculés au retour du gradient : la mémoire en dépend, pas le gradient
    args = ap.parse_args()
    torch.set_num_threads(1)
    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = dict(np.load(args.inputs, allow_pickle=True))
    if args.prefix:
        sel = np.array([str(s).startswith(args.prefix) for s in D["station_ids"]])
        for k in ("station_ids", "attributes", "area_km2"):
            D[k] = D[k][sel]
        for k in ("apport", "etp", "q_obs"):
            D[k] = D[k][:, sel]
    if args.covered_by:  # seulement les bassins dont l'indice topographique est connu sur plus de 90 % de l'aire
        z = np.load(args.covered_by, allow_pickle=True)
        cov = dict(zip((str(s) for s in z["station_ids"]), z["coverage"]))
        sel = np.array([cov.get(str(s), 0.0) > 0.9 for s in D["station_ids"]])
        for k in ("station_ids", "attributes", "area_km2", "basin_weights"):
            D[k] = D[k][sel]
        for k in ("apport", "etp", "q_obs"):
            D[k] = D[k][:, sel]
    dates = pd.DatetimeIndex(D["dates"])
    ids = [str(s) for s in D["station_ids"]]
    names = [str(c) for c in D["attribute_names"]]
    attrs = {c: torch.tensor(D["attributes"][:, i], dtype=dtype) for i, c in enumerate(names)}
    attrs["area_km2"] = torch.tensor(D["area_km2"], dtype=dtype)
    to_m3s = attrs["area_km2"] * 1000.0 / 86400.0
    apport = torch.tensor(D["apport"], dtype=dtype)
    etp = torch.tensor(D["etp"], dtype=dtype)
    q_obs = torch.tensor(D["q_obs"], dtype=dtype)
    doy = torch.tensor(dates.dayofyear.to_numpy())
    spin = np.flatnonzero(dates.year == 2000)
    train = np.flatnonzero((dates >= args.train_start) & (dates <= args.train_end))
    scored = np.asarray(dates[train] >= args.score_start)
    val = np.asarray((dates >= "2019-01-01") & (dates <= "2021-12-31"))
    thresholds = []
    for s in range(len(ids)):
        q = D["q_obs"][train, s]
        q = q[np.isfinite(q)]
        thresholds.append(float(np.quantile(q, 0.75)) if len(q) > 100 else float("inf"))
    thresholds = torch.tensor(thresholds, dtype=dtype)
    keep = torch.isfinite(thresholds)
    held_out = torch.zeros(len(ids), dtype=torch.bool)
    if args.fold is not None:
        fold_of, n_groups, load = independent_folds(torch.tensor(D["basin_weights"]), args.folds)
        held_out = torch.tensor(fold_of == args.fold)
        print(f"{n_groups} groupes de bassins indépendants, plis de {load} stations ; pli {args.fold} : {int((held_out & keep).sum())} stations écartées", flush=True)
    fit = keep & ~held_out
    mlps = {m for m in args.mlp.split(",") if m}
    torch.manual_seed(args.seed)
    model = BasinHillslope(attrs, mlps, args.rock_thickness)
    model.chunk_days = args.chunk_days
    model.kisch = args.kisch
    model.retention_below_roots = args.below_roots
    model.root_kv_factor = args.root_kv_factor
    if args.surface:
        model.surface_depth_m, model.surface_exponent = (float(v) for v in args.surface.split(","))
        model.learn_surface = args.learn_surface
        with torch.no_grad():
            model.log_surface_depth.fill_(math.log(model.surface_depth_m))
    model.porosity_suction_m = args.porosity_from_retention
    if args.aquifer:
        phi_, k_, base_ = args.aquifer.split(",")
        model.aquifer = base_
        with torch.no_grad():
            model.log_aquifer_porosity.fill_(math.log(float(phi_)))
            model.log_aquifer_k.fill_(math.log(float(k_) * 86400.0))
    model.retention = tuple(float(v) for v in args.retention.split(",")) if args.retention else None
    with torch.no_grad():
        model.log_decay.fill_(math.log(args.init_decay))
        model.log_anisotropy.fill_(math.log(args.init_anisotropy))
        model.log_macropore.fill_(math.log(args.init_macropore))
        model.log_rock_k.fill_(math.log(args.init_rock_k * 86400.0))
        model.log_lag.fill_(math.log(args.init_lag))
        model.log_sat_scale.fill_(math.log(args.init_sat_scale))
        if args.shallow:
            k0_, m0_ = (float(v) for v in args.shallow.split(","))
            model.shallow = True
            model.log_shallow_k.fill_(math.log(k0_ * 86400.0))
            model.log_shallow_decay.fill_(math.log(m0_))
        model.lake_lag.fill_(args.init_lake_lag)
    if args.freeze_sat_scale or args.topmodel:
        model.log_sat_scale.requires_grad_(False)
    model.lateral_scheme = args.lateral_scheme
    if args.hand:
        assert not args.tranches and not args.topmodel and not args.positions and args.aquifer, "--hand : zone saturée de Boussinesq, sans indice topographique"
        z = np.load(args.hand, allow_pickle=True)
        row = {str(s_): i for i, s_ in enumerate(z["station_ids"])}
        sel = [row[s_] for s_ in ids]
        assert bool(np.isfinite(z["fraction"][sel]).all()), f"géométrie manquante : {[s_ for s_, i in zip(ids, sel) if not np.isfinite(z['fraction'][i]).all()]}"
        fr = np.maximum(z["fraction"][sel], 1e-4)
        model.hand = {"fraction": torch.tensor(fr / fr.sum(1, keepdims=True), dtype=dtype), "span_m": torch.tensor(np.maximum(z["span_m"][sel], 1.0), dtype=dtype), "elevation_m": torch.tensor(z["elevation_m"][sel], dtype=dtype), "cdf": torch.tensor(z["cdf"][sel], dtype=dtype), "hand_knots_m": torch.tensor(z["hand_knots_m"], dtype=dtype)}
    if args.positions:
        assert not args.tranches and not args.topmodel, "--positions : versant plan, sans indice topographique"
        sh = args.position_ratio ** np.arange(args.positions)
        model.tranches = (torch.tensor(np.broadcast_to(sh / sh.sum(), (len(ids), args.positions)).copy(), dtype=dtype), None)
    if args.tranches:
        path_, n_ = args.tranches.split(",")
        n_ = int(n_)
        z = np.load(path_, allow_pickle=True)
        row = {str(s): i for i, s in enumerate(z["station_ids"])}
        sel = [row[s] for s in ids]
        assert bool((z["coverage"][sel] > 0.9).all()), f"indice topographique manquant : {[s for s, c in zip(ids, z['coverage'][sel]) if c <= 0.9]}"
        # Position k (0 à la rivière) : la bande des quantiles 1 - (k + 1) / N à 1 - k / N de l'indice, représentée par sa médiane ; largeur relative = part de l'aire en amont de sa face divisée par exp(TWI), qui porte à la fois la convergence et l'aplatissement du fond de vallée
        shares = np.array([float(v) for v in args.tranche_shares.split(",")]) if args.tranche_shares else np.full(n_, 1.0 / n_)
        assert len(shares) == n_ and abs(shares.sum() - 1.0) < 1e-9, "parts des tranches : N valeurs de somme 1"
        top = np.concatenate([[0.0], np.cumsum(shares)])  # part de l'aire au-dessus de l'indice de la face aval de chaque tranche, de la rivière vers la crête
        mid = 1.0 - 0.5 * (top[:-1] + top[1:])
        if args.tranche_exclude_wet:  # la queue haute de l'indice est le chenal, l'eau libre et les milieux humides, pas le versant : on la retire de la distribution, à hauteur de leur part du bassin
            wet = np.clip((D["attributes"][:, names.index("f_water")] + D["attributes"][:, names.index("f_wetland")]), 0.0, 0.5)
            twi_k = np.stack([np.interp(mid * (1.0 - wet[j]), z["probs"], z["quantiles"][i]) for j, i in enumerate(sel)])
        else:
            twi_k = np.stack([np.interp(mid, z["probs"], z["quantiles"][i]) for i in sel])
        upslope = 1.0 - top[:-1]
        w = upslope[None, :] * np.exp(-(twi_k - twi_k.max(1, keepdims=True)))
        model.tranches = (torch.tensor(np.broadcast_to(shares, (len(sel), n_)).copy(), dtype=dtype), torch.tensor(w / w.max(1, keepdims=True), dtype=dtype))
    if args.topmodel:
        assert not args.tranches, "TOPMODEL suppose deux positions"
        path_, n_ = args.topmodel.split(",")
        z = np.load(path_, allow_pickle=True)
        row = {str(s): i for i, s in enumerate(z["station_ids"])}
        sel = [row[s] for s in ids]
        cover = z["coverage"][sel]
        assert float(n_) == float(z["exponent"]), "exposant différent de celui de E[exp(TWI / n)] du fichier"
        assert bool((cover > 0.9).all()), f"indice topographique manquant : {[s for s, c in zip(ids, cover) if c <= 0.9]}"
        cdf = torch.tensor(np.broadcast_to(z["probs"], (len(sel), len(z["probs"]))).copy(), dtype=dtype)
        model.topmodel = TopmodelSaturation(TwiDistribution(torch.tensor(z["quantiles"][sel], dtype=dtype), cdf, min_tail_rate=1.0 / float(n_)), float(n_), mean_x=torch.tensor(z["mean_exp"][sel], dtype=dtype))
        model.topmodel_min_fill = args.topmodel_min_fill
    if args.resume:  # reprise d'un entraînement : paramètres d'un modèle enregistré, optimiseur repris à zéro
        print("reprise :", model.load_state_dict(torch.load(args.resume), strict=False))
    if args.freeze_routing:
        for p_ in (model.log_lag, model.lag_exponent, model.lake_lag):
            p_.requires_grad_(False)
    if args.train_only:  # seuls ces paramètres communs apprennent ; tout le reste, MLP compris, garde sa valeur de départ
        trainable = set(args.train_only.split(","))
        unknown = trainable - {n for n, _ in model.named_parameters()}
        assert not unknown, f"paramètres inconnus : {sorted(unknown)}"
        for n, p_ in model.named_parameters():
            p_.requires_grad_(n in trainable)
    globals_ = [p for n, p in model.named_parameters() if "." not in n and p.requires_grad]
    nets = [p for n, p in model.named_parameters() if "." in n and p.requires_grad]
    opt = torch.optim.Adam([{"params": globals_, "lr": args.lr}] + ([{"params": nets, "lr": args.lr_mlp}] if nets else []))
    print(f"{len(ids)} stations, {int(fit.sum())} à l'entraînement ; MLP : {sorted(mlps) or 'aucun'} ; {sum(p.numel() for p in model.parameters())} paramètres", flush=True)
    t_tr, t_spin = torch.tensor(train), torch.tensor(spin)
    pump = surf = None
    if args.withdrawals:  # prélèvements réels d'io-eau, par bassin
        z_w = np.load(args.withdrawals, allow_pickle=True)
        assert (pd.DatetimeIndex(z_w["dates"]) == dates).all(), "dates des prélèvements différentes de celles des entrées"
        row_w = {str(s_): i for i, s_ in enumerate(z_w["station_ids"])}
        sel_w = [row_w[s_] for s_ in ids]
        pump = torch.tensor(z_w["gw_pumping_mm"][:, sel_w], dtype=dtype)
        surf = torch.tensor(z_w["surface_net_mm"][:, sel_w], dtype=dtype)
        print(f"prélèvements : pompage souterrain médian {float(pump.mean(0).median()):.4f} mm/j, maximum {float(pump.mean(0).max()):.3f} mm/j ; apport net de surface médian {float(surf.mean(0).median()):+.4f} mm/j", flush=True)
    spin_inputs = (apport[t_spin], etp[t_spin]) if pump is None else (apport[t_spin], etp[t_spin], pump[t_spin])
    assert args.well_reading == "top" or args.hand or (args.positions and args.position_ratio == 1.0), "--well-reading mean : positions d'aires égales (--positions) ou parts mesurées (--hand)"
    sig = signature_targets(D, train, to_m3s.numpy(), Path(args.inputs).parent, ids) if args.w_signatures > 0 or args.w_wet_prior > 0 or args.w_wells_shape > 0 else None
    well_series = well_series_targets(args.wells_series, dates, train, ids) if args.w_wells_shape > 0 else None
    mapped_wet = attrs["f_wetland"] + attrs["f_water"]
    if sig is not None:
        print(f"signatures : {int(sig['has_rec'].sum())} stations à récession, {int(sig['has_well'].sum())} stations à puits", flush=True)
    storms = storm_targets(D, train, to_m3s.numpy(), ids) if args.w_storms > 0 else None
    log = []
    for it in range(args.iterations + 1):
        t0 = time.time()
        line = {"iteration": it}
        if it % args.every == 0 or it == args.iterations:
            with torch.no_grad():
                routed_all, out_all, _ = model(apport, etp, spinup=spin_inputs, keep=True, pumping=pump, surface_net=surf)
            q_all = routed_all * to_m3s
            tab = validation_table(q_obs[val].double(), q_all[val].double(), doy[val], thresholds.double(), ids)
            ok = keep.numpy() & np.isfinite(tab.sum(axis=1).to_numpy())
            line["perte_validation"] = float(tab[ok].sum(axis=1).mean())
            if args.fold is not None:
                line["perte_validation_ecartees"] = float(tab[ok & held_out.numpy()].sum(axis=1).mean())
            tab["ecartee"] = held_out.numpy()
            tab.to_csv(out_dir / f"validation-it{it:04d}.csv")
            np.savez_compressed(out_dir / f"series-it{it:04d}.npz", q_sim=q_all.numpy(), q_obs=D["q_obs"], dates=D["dates"], station_ids=np.array(ids, dtype=object), **{k: v.numpy() for k, v in out_all.items()})
            torch.save(model.state_dict(), out_dir / f"modele-it{it:04d}.pt")
        if it < args.iterations:
            routed, out_tr, _ = model(apport[t_tr], etp[t_tr], spinup=spin_inputs, keep=sig is not None or well_series is not None, pumping=None if pump is None else pump[t_tr], surface_net=None if surf is None else surf[t_tr])
            q_sim = routed * to_m3s
            flow_loss = training_loss(q_obs[t_tr][scored][:, fit].double(), q_sim[scored][:, fit].double(), doy[t_tr][scored], thresholds[fit].double())
            line["perte_debit"] = float(flow_loss.detach())
            loss = args.w_flow * flow_loss
            if sig is not None:
                terms = signature_terms(routed, out_tr["water_table_depth"], sig, fit, args.well_reading, None if model.hand is None else model.hand["fraction"], band=math.log(args.band_tolerance))
                for k_, v_ in terms.items():
                    line[k_] = float(v_.detach()) if torch.is_tensor(v_) else v_
                w_low, w_high, w_wells, w_amp = (list(float(v) for v in args.w_sig_terms.split(",")) + [0.0])[:4]
                loss = loss + args.w_signatures * (w_low * terms["sig_vidange_bas"] + w_high * terms["sig_vidange_haut"] + w_wells * terms["sig_puits"] + w_amp * terms["sig_amplitude"])
                loss = loss + args.w_band * (terms["vidange_bas_hors_bande"] + terms["vidange_haut_hors_bande"])
                if args.w_wet_prior > 0:
                    wet_terms = wet_prior_term(out_tr["saturated_fraction"], sig, mapped_wet, fit, mode=args.wet_prior_mode)
                    for k_, v_ in wet_terms.items():
                        line[k_] = float(v_.detach()) if torch.is_tensor(v_) else v_
                    loss = loss + args.w_wet_prior * wet_terms["prior_humide"]
                if well_series is not None:
                    ws_terms = well_series_term(out_tr["water_table_depth"], model.params().fraction.detach(), well_series, fit)
                    for k_, v_ in ws_terms.items():
                        line[k_] = float(v_.detach()) if torch.is_tensor(v_) else v_
                    loss = loss + args.w_wells_shape * ws_terms["sig_puits_forme"]
            if storms is not None:
                st_terms = storm_term(routed, storms, fit, band=math.log(args.band_tolerance))
                for k_, v_ in st_terms.items():
                    line[k_] = float(v_.detach()) if torch.is_tensor(v_) else v_
                loss = loss + args.w_storms * st_terms["sig_orages"] + args.w_band * st_terms["orages_hors_bande"]
            opt.zero_grad()
            loss.backward()
            line["perte_entrainement"] = float(loss.detach())
            if args.grad_detail:
                for n_, p_ in model.named_parameters():
                    if p_.grad is not None and "." not in n_:
                        line["grad_" + n_] = float(p_.grad.norm())
                for net in model.mlps:
                    line["grad_mlp_" + net] = float(torch.sqrt(sum((p_.grad ** 2).sum() for p_ in getattr(model, net).parameters() if p_.grad is not None)))
            raw = sorted(((float(p.grad.norm()), n) for n, p in model.named_parameters() if p.grad is not None), reverse=True)[:4]
            line["norme_gradient"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if not math.isfinite(line["norme_gradient"]):  # un pas sur un gradient non fini détruit le modèle : arrêt, pas dix itérations de NaN
                print("gradient non fini, arrêt : " + ", ".join(n_ for n_, p_ in model.named_parameters() if p_.grad is not None and not torch.isfinite(p_.grad).all()), flush=True)
                pd.DataFrame(log + [line]).to_csv(out_dir / "journal.csv", index=False)
                sys.exit(1)
            if line["norme_gradient"] > 100.0:  # pic : quels paramètres le portent, avant écrêtage, et l'état qui l'a produit
                print("pic de gradient : " + ", ".join(f"{n} {g:.3g}" for g, n in raw), flush=True)
                torch.save(model.state_dict(), out_dir / f"pic-it{it:04d}.pt")
            opt.step()
        line["secondes"] = time.time() - t0
        line.update({"anisotropie": float(torch.exp(model.log_anisotropy)), "macropores": float(torch.exp(model.log_macropore)), "decroissance": float(torch.exp(model.log_decay)), "echelle_saturee_m": float(torch.exp(model.log_sat_scale)), "kc": float(model.kc()), "delai_j": float(torch.exp(model.log_lag)), "exposant_delai": float(model.lag_exponent), "roc_k_m_s": float(torch.exp(model.log_rock_k)) / 86400.0, "roc_porosite": float(torch.exp(model.log_rock_porosity)), "stress_psi50_m": float(torch.exp(model.log_stress_psi50)), "stress_forme": float(torch.exp(model.log_stress_shape))})
        line.update(law_summary(model))
        if model.surface_depth_m > 0.0:
            line["epaisseur_horizon_m"] = float(torch.exp(model.log_surface_depth).clamp(0.02, 0.3)) if model.learn_surface else model.surface_depth_m
        if model.aquifer is not None:
            with torch.no_grad():
                pr = model.params()
                line["porosite_drainage"] = float(pr.drainable_porosity.median())
                line["k_aquifere_m_s"] = float(pr.ks_lateral.median()) / 86400.0
                if pr.ks_shallow is not None:
                    line["k_sol_permeable_m_s"] = float(pr.ks_shallow.median()) / 86400.0
                    line["decroissance_sol_permeable_m"] = float(pr.shallow_decay_m.median())
        log.append(line)
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in line.items()), flush=True)
        pd.DataFrame(log).to_csv(out_dir / "journal.csv", index=False)


if __name__ == "__main__":
    main()
