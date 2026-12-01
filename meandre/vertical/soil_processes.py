"""Processus de sol DÉCLARÉS par couche, à la manière de Raven.

Pourquoi. Les sorties de la colonne étaient codées en dur, une branche par hypothèse, et dix-sept
variables d'environnement s'étaient accumulées pour les activer. Chaque question nouvelle ajoutait
un `if`. Raven prend le problème à l'envers : un profil de sol porte des couches, chaque couche
porte des processus, et chaque processus a une forme fonctionnelle NOMMÉE, choisie dans un
catalogue dont les plages de paramètres sont publiées. On déclare au lieu de brancher.

Les noms de formes sont ceux de Raven 3.8, délibérément, pour que la littérature s'applique sans
traduction et pour cesser de réinventer des lois. La sortie latérale ajoutée le 2026-09-19, qui
vide linéairement ce qui dépasse la capacité au champ, est exactement `BASE_THRESH_POWER` avec un
exposant de un ; elle avait été écrite à la main faute d'avoir regardé le catalogue.

Fidélité. Sans déclaration, la colonne garde le chemin de code d'origine et reproduit Hydrotel au
bit près : c'est la condition pour que les harnais de validation par UHRH contre le binaire C++
restent valables. La déclaration par défaut, `hydrotel_profile()`, décrit ce même comportement et
un test vérifie que les deux chemins coïncident exactement.

Vocabulaire. Raven nomme `baseflow` toute sortie latérale d'un réservoir de sol vers le cours
d'eau, y compris depuis une couche superficielle ; Hydrotel nomme la même chose hypodermique et
réserve le débit de base à ce qui sort de l'aquifère. Ce module suit Raven pour les noms de
formes et Hydrotel pour la destination des flux, qui reste celle du clone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

# Identifiants en anglais, y compris dans la configuration : c'est la convention du dépôt.
KIND_LATERAL = "lateral"
KIND_PERCOLATION = "percolation"
KIND_RUNOFF = "runoff"
KINDS = (KIND_LATERAL, KIND_PERCOLATION, KIND_RUNOFF)


def _storage_above(ctx, prm):
    """Stock au-dessus d'un niveau de la couche, en mètres, coupé net ou lissé (2026-10-02).

    `threshold` choisit le niveau : « field_capacity » (défaut, eau gravitaire) ou
    « wilting_point » (eau disponible, que le sol rend lentement par capillarité). `smooth`
    (mètres, donné en `smooth_mm`) remplace la coupure par une transition douce,
    smooth · softplus(stock / smooth) : le flux reste continu et dérivable au passage du
    niveau, sans porte ni bascule de conductivité. Sans `smooth`, la coupure d'origine.
    """
    level = ctx["theta_wp"] if prm.get("threshold", "field_capacity") == "wilting_point" else ctx["theta_fc"]
    s = (ctx["theta"] - level) * ctx["thickness"]
    w = prm.get("smooth")
    if w is None:
        return torch.clamp(s, min=0.0)
    return w * torch.nn.functional.softplus(s / w)


def _conductivity(ctx, prm):
    """Conductivité à la teneur en eau courante, K(theta). Si le processus déclare `conductivity`
    (un nombre en m/h, ou une valeur par tronçon posée par le pilote, par exemple celle du
    substratum tirée de la classe de drainage), la courbe K(theta) de la couche est rééchelonnée
    pour valoir cette conductivité à saturation : la dynamique est celle du dépôt, la forme reste
    celle du sol (2026-10-27)."""
    k = ctx["conductivity"]
    c = prm.get("conductivity")
    if c is None:
        return k
    return k / torch.clamp(ctx["k_sat"], min=1e-12) * torch.as_tensor(c, dtype=k.dtype, device=k.device)


def base_linear(ctx, prm):
    """Darcy le long du versant, forme d'Hydrotel pour la couche 2 : K(theta) · sin(pente) · z.

    `exponent` (2026-11-19) remplace l'exposant de Campbell 2b + 3 de la conductivité relative,
    K = K_sat · (theta / theta_s)^exponent, à conductivité à saturation inchangée. L'exposant de
    Campbell (8,3 dans le modèle figé) fait décroître le flux d'autant plus lentement que la couche
    s'assèche ; sans `exponent`, la courbe de Campbell d'origine."""
    n = prm.get("exponent")
    if n is None:
        k = _conductivity(ctx, prm)
    else:
        se = torch.clamp(ctx["theta"] / torch.clamp(ctx["porosity"], min=1e-6), 0.0, 1.0)
        k = ctx["k_sat"] * se.pow(n)
    return k * ctx["sin_slope"] * ctx["thickness"] * prm.get("factor", 1.0)


def base_thresh_power(ctx, prm):
    """Vidange de l'eau gravitaire avec sa propre constante de temps, exposant libre.

    Q = (S_grav / tau) · (S_grav / S_max)^(n-1), soit linéaire pour n = 1. Un exposant
    supérieur à un relâche vite à stock plein et lentement à stock bas, ce que le diagnostic
    du 2026-09-18 réclamait pour l'aquifère et qui vaut aussi ici.

    CONVERGENCE. La condition de Courant se resserre quand la couche reste pleine. Mesuré le
    2026-09-19 sur une couche de 2,70 m : à tau = 5 jours la loi est convergée dès 64 sous-pas,
    266,7 mm contre 267,9 à 512 ; à tau = 20 jours elle ne l'est pas, 168,2 contre 204,4.
    """
    s = _storage_above(ctx, prm)
    q = s / prm["tau"]
    n = prm.get("exponent", 1.0)
    if n != 1.0:
        # ECHELLE (2026-09-29). Rapportee a la capacite gravitaire de toute la couche, une
        # couche profonde de 2,65 m donne 185 mm d'echelle : quelques millimetres d'exces font
        # une fraction infime, et la sortie s'eteint (mesure : l'hypodermique tombe de 1,6 a
        # 0,3 mm/j, KGE de 0,64 a 0,38). `scale_mm` donne l'echelle de l'exces, en millimetres,
        # au-dela de laquelle la loi amplifie ; sans elle, l'ancien comportement.
        s_ref = prm.get("scale")
        if s_ref is None:
            s_ref = torch.clamp(ctx["porosity"] - ctx["theta_fc"], min=1e-9) * ctx["thickness"]
            ratio = torch.clamp(s / s_ref, min=0.0, max=1.0)
        else:
            # `max_ratio` borne l'amplification : sans borne, une pluie de 60 mm sur une
            # echelle de 5 mm multiplie la sortie par douze et double la pointe annuelle
            # (mesure sur la Chateauguay, 2026-09-29).
            ratio = torch.clamp(s / s_ref, min=0.0, max=float(prm.get("max_ratio", float("inf"))))
        q = q * ratio ** (n - 1.0)
    return q


def perc_linear(ctx, prm):
    """Percolation d'Hydrotel : krec · z · theta, linéaire en teneur en eau.

    Conséquence mesurée et consignée : linéaire en theta, le flux ne s'annule jamais et la
    couche s'épingle à saturation, d'où une recharge plate. C'est la loi du clone fidèle, et
    la raison pour laquelle une forme à seuil a été ajoutée à côté.
    """
    return prm["krec"] * ctx["thickness"] * ctx["theta"]


def perc_thresh_power(ctx, prm):
    """Percolation de l'eau gravitaire seule, avec constante de temps et exposant libre."""
    return base_thresh_power(ctx, prm)


def perc_gravity(ctx, prm):
    """Écoulement gravitaire sous gradient unitaire : le flux vaut la conductivité de la couche à
    sa teneur en eau, K(theta) (2026-10-27). La vidange suit ainsi le sol, sans constante de
    temps : rapide quand la couche est humide, lente sous la capacité au champ, où K(theta)
    s'effondre. Un plafond déclaré représente le substratum."""
    return _conductivity(ctx, prm) * prm.get("factor", 1.0)


def _relative_saturation(ctx, prm):
    """Saturation relative de la couche ; plancher 1e-6, pour que la derivee de Se^c par rapport a
    c, Se^c · ln Se, reste finie dans une couche sechee.

    `saturation` choisit le zero de l'echelle : « porosity » (defaut), Se = theta / theta_s ;
    « field_capacity », Se = (theta - theta_fc) / (theta_s - theta_fc), l'eau gravitaire seule, qui
    ne s'ecoule pas sous la capacite au champ (2026-11-17 : appris de zero avec theta / theta_s,
    l'exposant c montait a sa borne de 100, mediane 79, pour fabriquer ce seuil)."""
    if prm.get("saturation", "porosity") == "field_capacity":
        span = torch.clamp(ctx["porosity"] - ctx["theta_fc"], min=1e-6)
        return torch.clamp((ctx["theta"] - ctx["theta_fc"]) / span, 1e-6, 1.0)
    return torch.clamp(ctx["theta"] / torch.clamp(ctx["porosity"], min=1e-6), 1e-6, 1.0)


def perc_power_law(ctx, prm):
    """Percolation de Darcy sous gradient unitaire, conductivite relative en puissance (2026-11-16).

    q = K · Se^c, Se = theta / theta_s : a saturation le flux vaut la conductivite verticale K ;
    il s'effondre d'autant plus vite que l'exposant de connectivite c est grand. Ni seuil de
    capacite au champ, ni constante de temps : K et c sont appris par troncon (`k = "k_vert_3"`,
    `exponent = "c_conn_3"`), parce que ni la granulometrie ni une carte ne les predisent.
    Forme PERC_POWER_LAW de Raven, rapportee a la saturation de la couche."""
    return prm["k"] * _relative_saturation(ctx, prm).pow(prm["exponent"])


def base_slope_power(ctx, prm):
    """Ecoulement lateral de Darcy le long du versant, conductivite relative en puissance (2026-11-16).

    q = K · Se^c · sin(pente) · z, la forme de BASE_LINEAR (Hydrotel) ou K(theta) de Campbell,
    dont l'exposant 2b+3 vient de la texture, est remplace par une conductivite laterale et un
    exposant appris par troncon (`k = "k_lat_3"`, `exponent = "c_conn_3"`). La pente est mesuree."""
    return prm["k"] * _relative_saturation(ctx, prm).pow(prm["exponent"]) * ctx["sin_slope"] * ctx["thickness"]


def base_hillslope_saturated(ctx, prm):
    """Ecoulement rapide dans un versant sature au-dessus du substratum.

    ``q = f · K_sat · sin(pente) · h / L``. ``L`` est la longueur moyenne de
    versant deduite de l'aire locale et de la longueur du cours d'eau, et ``f``
    est un facteur sans dimension, borne et appris. Il represente la
    conductivite effective des voies rapides (macropores, plans de litage), pas
    la conductivite de matrice. La loi est donc distincte de BASE_SLOPE_POWER,
    dont le parametre ``k`` amalgamait deja conductivite et longueur.

    A pente et conductivite constantes, la recession de cette loi est
    exponentielle. Ce fait est teste explicitement : la forme quadratique de
    Boussinesq demanderait une autre declaration et ne doit pas etre invoquee
    pour valider cette loi lineaire en hauteur saturee.
    """
    length = torch.as_tensor(ctx["hillslope_length_m"], dtype=ctx["thickness"].dtype,
                             device=ctx["thickness"].device)
    if not ctx.get("hillslope_length_checked", False):
        if not torch.all(torch.isfinite(length) & (length > 0)):
            raise ValueError("la longueur de versant doit etre finie et strictement positive")
    h = _storage_above(ctx, prm) / torch.clamp(ctx["porosity"] - ctx["theta_fc"], min=1e-6)
    return (prm["factor"] * ctx["k_sat"] * ctx["sin_slope"] * h
            / torch.clamp(length, min=1.0))


def river_bed_depth(area_km2, hand_m=None):
    """Profondeur du lit sous la surface du sol (m) par troncon, ou None sous column.river_bed_depth = none (2026-12-01).

    Geometrie hydraulique a pleins bords, d = a A^b, A l'aire drainee du troncon (km2), a et b de column.river_bed_coefficient et
    column.river_bed_exponent (Bieger et al. 2015, JAWRA 51(3), tableau 3), A plafonnee par column.river_bed_area_max_km2 si pose.
    Sous « hand_plus_channel », la surface de la colonne est la surface moyenne du versant : le lit est sous elle de la hauteur moyenne
    au-dessus du drainage du troncon, `hand_m` (m, column.river_bed_hand_table), plus d (audit physique du 2026-12-01, defaut 3)."""
    from meandre.utils import settings
    mode = settings.get("column.river_bed_depth")
    if mode == "none":
        return None
    if mode not in ("hydraulic_geometry", "hand_plus_channel"):
        raise ValueError(f"column.river_bed_depth inconnu : {mode!r} (attendu none, hydraulic_geometry ou hand_plus_channel)")
    if area_km2 is None:
        raise ValueError(f"column.river_bed_depth = {mode} demande l'aire drainee du troncon (area_km2_physical)")
    hand = None
    if mode == "hand_plus_channel":
        if hand_m is None:
            raise ValueError("column.river_bed_depth = hand_plus_channel demande la hauteur au-dessus du drainage par troncon (column.river_bed_hand_table)")
        hand = torch.as_tensor(hand_m)
        if not torch.all(torch.isfinite(hand) & (hand >= 0)):
            raise ValueError("column.river_bed_depth : hauteur au-dessus du drainage non finie ou negative sur certains troncons")
    a = settings.get("column.river_bed_coefficient")
    b = settings.get("column.river_bed_exponent")
    if a is None or b is None:
        raise ValueError(f"column.river_bed_depth = {mode} demande column.river_bed_coefficient et column.river_bed_exponent")
    area = torch.as_tensor(area_km2)
    cap = settings.get("column.river_bed_area_max_km2")
    if cap is not None:
        area = torch.clamp(area, max=float(cap))
    if not torch.all(torch.isfinite(area) & (area > 0)):
        raise ValueError("column.river_bed_depth : aire drainee non finie ou nulle sur certains troncons")
    channel = float(a) * area.pow(float(b))
    if hand is None:
        return channel
    return hand.to(dtype=channel.dtype, device=channel.device) + channel


def _above_bed(ctx, h):
    """Epaisseur saturee au-dessus du lit, max(h − (z_base − d), 0), h l'epaisseur saturee depuis la base de la couche, z_base la
    profondeur de la base sous la surface, d celle du lit ; h elle-meme sans lit."""
    bed = ctx.get("river_bed_depth_m")
    if bed is None:
        return h
    return torch.clamp(h - torch.clamp(ctx["base_depth_m"] - bed, min=0.0), min=0.0)


def base_dupuit(ctx, prm):
    """Ecoulement lateral de Dupuit sur la partie saturee de la couche (2026-11-20, profil unifie).

    ``q = f · K_sat · h · (sin(pente) + 2 h / L) / L``, par unite de surface du versant. ``h`` est
    l'epaisseur saturee, z (theta − theta_fc) / (theta_s − theta_fc) ; ``L`` la longueur du versant ;
    ``f`` le rapport de la conductivite laterale a l'echelle du versant a la conductivite verticale de
    la matrice (anisotropie et voies rapides ; un nombre, ou la sortie ``hillslope_factor`` du champ).
    Le gradient hydraulique est la pente du terrain plus celle de la surface libre, 2 h / L : sur un
    terrain plat la loi est celle de Dupuit-Boussinesq, 2 K h² / L², sur un versant raide l'ecoulement
    cinematique K h sin(pente) / L. La meme forme sert a toutes les couches sous l'interface : seuls
    leurs parametres different. Sous la capacite au champ la couche n'a pas d'ecoulement lateral."""
    length = torch.clamp(torch.as_tensor(ctx["hillslope_length_m"], dtype=ctx["thickness"].dtype, device=ctx["thickness"].device), min=1.0)
    if not ctx.get("hillslope_length_checked", False):
        if not torch.all(torch.isfinite(length) & (length > 0)):
            raise ValueError("la longueur de versant doit etre finie et strictement positive")
    if ctx.get("hydrostatic") is not None:
        # Equilibre hydrostatique (column.lateral_transmissivity = hydrostatic, 2026-11-25) : transmissivite T = integrale de K sur
        # l'epaisseur et epaisseur saturee h lues dans la table de la couche ; T est mise a l'echelle de la conductivite courante
        # (viscosite comprise) par le rapport a celle de la table.
        from meandre.vertical.hydrostatic import interpolate
        theta_bar, transmissivity, h_table, ks_table = ctx["hydrostatic"]
        t, h = interpolate(ctx["theta"], theta_bar, transmissivity, h_table)
        t = t * ctx["k_sat"] / torch.clamp(ks_table, min=1e-30)
        return prm["factor"] * t * (ctx["sin_slope"] + 2.0 * h / length) / length
    h = _storage_above(ctx, prm) / torch.clamp(ctx["porosity"] - ctx["theta_fc"], min=1e-6)
    # Lit de la riviere (column.river_bed_depth) : seule la partie saturee au-dessus du lit s'ecoule, sous la charge de la nappe au-dessus du lit.
    h = _above_bed(ctx, h)
    return prm["factor"] * ctx["k_sat"] * h * (ctx["sin_slope"] + 2.0 * h / length) / length


def perc_interface(ctx, prm):
    """Percolation vers le milieu du dessous, Darcy sous gradient unitaire (2026-11-20, profil unifie).

    Le flux vaut la conductivite de l'interface, moyenne harmonique de K(theta) de la couche et de la
    conductivite du milieu du dessous, ``k_below`` (m/h ; un nombre, ou une valeur par troncon comme
    celle du roc tiree de la lithologie). Il est donc borne par le moins conducteur des deux : un roc
    peu permeable retient l'eau dans le depot, un sol sec ne percole pas."""
    k = _conductivity(ctx, prm)
    below = torch.as_tensor(prm["k_below"], dtype=k.dtype, device=k.device)
    return 2.0 * k * below / torch.clamp(k + below, min=1e-30)


def spill_gw(ctx, prm):
    """Débordement commandé par la nappe (2026-11-04, R481 à R486).

    Les crues observées dépendent du stock lent du bassin (pente 0,49), pas de la pluie récente,
    et préfèrent un seuil à une part proportionnelle (R484). Le tronçon porte une capacité de
    rétention de l'apport du jour (dépressions, horizons perchés) dont la part libre diminue quand
    la nappe monte : capacité libre = capacité · max(plancher, 1 − s_gw / référence). L'apport qui
    la dépasse ruisselle, le reste s'infiltre. Nappe basse : capacité entière, rien ne déborde aux
    orages ordinaires et l'eau d'étiage n'est pas touchée. Paramètres : `capacity` et `reference`
    (TOML : `capacity_mm`, `reference_mm`), `floor` (0,05 par défaut). Retourne le ruissellement en
    mètres pour le pas.
    """
    s = ctx.get("s_gw")
    if s is None:
        raise ValueError("la forme SPILL_GW demande la nappe libre : le contexte doit porter s_gw")
    ref = torch.as_tensor(prm["reference"], dtype=s.dtype, device=s.device)
    cap = torch.as_tensor(prm["capacity"], dtype=s.dtype, device=s.device)
    free = cap * torch.clamp(1.0 - s / ref, min=float(prm.get("floor", 0.05)), max=1.0)
    return torch.clamp(ctx["input"] - free, min=0.0)


# Catalogue. La clé est le nom Raven, la valeur la fonction et les paramètres exigés.
FORMS = {
    "BASE_LINEAR": (base_linear, ()),
    "BASE_THRESH_POWER": (base_thresh_power, ("tau",)),
    "PERC_LINEAR": (perc_linear, ("krec",)),
    "PERC_THRESH_POWER": (perc_thresh_power, ("tau",)),
    "PERC_GRAVITY": (perc_gravity, ()),
    "SPILL_GW": (spill_gw, ("capacity", "reference")),
    "PERC_POWER_LAW": (perc_power_law, ("k", "exponent")),
    "BASE_SLOPE_POWER": (base_slope_power, ("k", "exponent")),
    "BASE_HILLSLOPE_SATURATED": (base_hillslope_saturated, ("factor",)),
    "BASE_DUPUIT": (base_dupuit, ("factor",)),
    "PERC_INTERFACE": (perc_interface, ("k_below",)),
}

FORMS_BY_KIND = {
    KIND_LATERAL: ("BASE_LINEAR", "BASE_THRESH_POWER", "BASE_SLOPE_POWER", "BASE_HILLSLOPE_SATURATED", "BASE_DUPUIT"),
    KIND_PERCOLATION: ("PERC_LINEAR", "PERC_THRESH_POWER", "PERC_GRAVITY", "PERC_POWER_LAW", "PERC_INTERFACE"),
    # Un processus « runoff » porte sur l'apport du jour, avant le sol ; sa manette est le stock
    # de nappe du contexte.
    KIND_RUNOFF: ("SPILL_GW",),
}


@dataclass(frozen=True)
class SoilProcess:
    """Un processus attaché à une couche. `layer` est indexé à partir de 1, comme en TOML."""
    layer: int
    kind: str
    form: str
    params: dict = field(default_factory=dict)
    # Plafond du flux, en unites internes, ou le NOM d'une sortie du champ spatial a
    # resoudre par troncon. None pour aucun plafond.
    ceiling: float | str | None = None
    # Parametres APPRIS (2026-10-01) : noms parmi ceux de `params` et « ceiling ». La valeur
    # declaree sert de depart ; la colonne cree un scalaire en espace logarithmique.
    learn: tuple = ()

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"processus de type « {self.kind} » inconnu, attendu {KINDS}")
        if self.form not in FORMS:
            raise ValueError(f"forme « {self.form} » absente du catalogue : {sorted(FORMS)}")
        if self.form not in FORMS_BY_KIND[self.kind]:
            raise ValueError(f"la forme « {self.form} » ne convient pas a un processus "
                             f"« {self.kind} » ; formes valides {FORMS_BY_KIND[self.kind]}")
        for key in FORMS[self.form][1]:
            if key not in self.params:
                raise ValueError(f"forme « {self.form} » : parametre « {key} » manquant")
        if self.layer < 1:
            raise ValueError("les couches sont numerotees a partir de 1")
        for key in self.learn:
            if key != "ceiling" and key not in self.params:
                raise ValueError(f"parametre appris « {key} » absent du processus : {sorted(self.params)} ou ceiling")
            if key == "ceiling" and self.ceiling is None:
                raise ValueError("plafond appris sans plafond declare")

    def describe(self) -> str:
        """Une ligne lisible dans un journal, quel que soit le type du plafond.

        Le formatage vit ICI et non dans le pilote : une premiere version imprimait le
        plafond avec un format numerique, ce qui plante des qu'il nomme une sortie du champ
        au lieu de porter un nombre. Le defaut a coute deux passes le 2026-09-21, dans un
        script qu'aucun test ne couvre. Sous test, il ne peut plus se reproduire.
        """
        end = f"couche {self.layer} {self.kind} {self.form}"
        if self.params:
            end += " " + " ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
                                   for k, v in sorted(self.params.items()))
        if self.ceiling is None:
            return end
        if isinstance(self.ceiling, str):
            return f"{end} | plafond pris du champ spatial : {self.ceiling}"
        return f"{end} | plafond {float(self.ceiling):.3e} m/h"

    def resolved(self, fields: dict):
        """Remplace les valeurs SYMBOLIQUES par les tenseurs du champ spatial.

        Une valeur de configuration peut nommer une sortie du champ au lieu de donner un
        nombre, par exemple `ceiling_mm_per_day = "k_sub"`. C'est ce qui rend un plafond
        spatial : le champ le prédit par tronçon depuis la texture du sol, qui l'explique à
        27 % contre le témoin, là où l'exposant et les constantes de temps ne sont prédits
        par aucune covariable disponible et restent donc uniformes.
        """
        from dataclasses import replace

        ceiling_value = self.ceiling
        if isinstance(ceiling_value, str):
            if ceiling_value not in fields:
                raise KeyError(f"plafond « {ceiling_value} » absent du champ spatial : "
                               f"sorties connues {sorted(fields)}")
            ceiling_value = fields[ceiling_value]
        params = {k: (fields[v] if isinstance(v, str) and v in fields else v)
                  for k, v in self.params.items()}
        if ceiling_value is self.ceiling and params == self.params:
            return self
        return replace(self, ceiling=ceiling_value, params=params)

    def flux(self, ctx):
        """Flux en mètres par heure, dans les unités internes de la boucle de sous-pas."""
        q = FORMS[self.form][0](ctx, self.params)
        # VISCOSITE (R384) : les vidanges a constante de temps sont des ecoulements gravitaires,
        # proportionnels a la conductivite donc a l'inverse de la viscosite. Les formes qui lisent
        # deja la conductivite (BASE_LINEAR, PERC_GRAVITY) la recoivent corrigee.
        if ctx.get("visc") is not None and self.form not in ("BASE_LINEAR", "PERC_GRAVITY", "BASE_HILLSLOPE_SATURATED", "BASE_DUPUIT", "PERC_INTERFACE"):
            q = q * ctx["visc"]
        # FRACTION D'OCCUPATION (2026-10-08, R346) : `cover = "agri"` restreint le flux à la part
        # du tronçon portant cette occupation, multipliée par `share` (1 par défaut). Un chemin
        # d'événement propre aux terres cultivées drainées se déclare ainsi. Le contexte expose
        # aujourd'hui `agri_frac` ; une autre occupation demande sa fraction dans le contexte.
        cover = self.params.get("cover")
        if cover is not None:
            frac = ctx.get(f"{cover}_frac")
            if frac is None:
                raise KeyError(f"occupation « {cover} » absente du contexte du sol (fractions connues : "
                               f"{sorted(k[:-5] for k in ctx if k.endswith('_frac'))})")
            q = q * torch.clamp(frac * self.params.get("share", 1.0), 0.0, 1.0)   # `share` peut etre appris (tenseur)
        elif "share" in self.params:
            # Sans occupation, `share` est la part du flux prise sur toutes les occupations
            # (2026-10-15).
            q = q * torch.clamp(torch.as_tensor(self.params["share"], dtype=q.dtype, device=q.device), 0.0, 1.0)
        # PLAFOND RETIRE (groundwater.percolation_ceiling = none, 2026-11-26) : la boucle du sol pose `percolation_ceiling_off`
        # dans le contexte ; une percolation suit alors sa loi seule, bornee par la conductivite du dessous.
        if self.ceiling is not None and not (self.kind == "percolation" and ctx.get("percolation_ceiling_off", False)):
            if isinstance(self.ceiling, str):
                raise RuntimeError(f"plafond « {self.ceiling} » non resolu : appeler "
                                   f"SoilProfile.resolved() avec les sorties du champ")
            q = torch.minimum(q, torch.as_tensor(self.ceiling, dtype=q.dtype, device=q.device))
        return q


@dataclass
class SoilProfile:
    """Le profil complet : un nombre de couches et les processus qui y sont attachés.

    Le nombre de couches est porté ici et non codé en dur, de sorte qu'en généraliser la
    valeur soit une extension et non une réécriture. La boucle du clone en traite trois
    aujourd'hui ; ce champ dit lesquelles sont déclarées, et la vérification refuse une
    couche hors du profil.
    """
    layers: int = 3
    processes: tuple[SoilProcess, ...] = ()

    def __post_init__(self):
        for proc in self.processes:
            if proc.layer > self.layers:
                raise ValueError(f"processus sur la couche {proc.layer} d'un profil qui en "
                                 f"compte {self.layers}")

    def resolved(self, fields: dict):
        """Profil dont les valeurs symboliques sont remplacées par les tenseurs du champ."""
        taken = tuple(p.resolved(fields) for p in self.processes)
        if all(a is b for a, b in zip(taken, self.processes)):
            return self
        return SoilProfile(layers=self.layers, processes=taken)

    def of(self, layer: int, kind: str):
        """Les processus d'un type attachés à une couche, dans l'ordre de déclaration."""
        return tuple(p for p in self.processes if p.layer == layer and p.kind == kind)

    def total(self, layer: int, kind: str, ctx):
        """Somme des flux d'un type sur une couche, ou None si aucun n'est déclaré."""
        selected = self.of(layer, kind)
        if not selected:
            return None
        q = selected[0].flux(ctx)
        for proc in selected[1:]:
            q = q + proc.flux(ctx)
        return q


# Conversions entre les unites LISIBLES de la configuration et les unites INTERNES de la
# boucle de sous-pas, qui travaille en heures et en metres. Elles vivent ici pour que la
# section TOML se lise sans connaitre la boucle : un hydrologue ecrit des jours et des
# millimetres par jour.
HOURS_PER_DAY = 24.0
M_PER_MM = 1.0e-3
RESERVED_KEYS = {"layer", "kind", "form", "ceiling_mm_per_day", "tau_days", "learn"}


def from_toml(section: dict | None) -> SoilProfile | None:
    """Construit un profil depuis une section `[soil]` de TOML. None si la section est absente.

        [soil]
        layers = 3
        [[soil.process]]
        layer = 3
        kind = "percolation"
        form = "PERC_THRESH_POWER"
        tau_days = 2.0
        ceiling_mm_per_day = 3.0

    Les unites de la configuration sont le jour et le millimetre par jour ; la conversion
    vers les heures et les metres par heure de la boucle se fait ici.
    """
    # PIEGE EVITE DE JUSTESSE (2026-09-20). Une section `[soil]` existe DEJA dans les
    # configurations regionales, pour `hydrotel_calib_dir`. Rendre un profil des qu'elle est
    # presente aurait donne un profil VIDE, donc un sol sans aucun flux, sur toutes les
    # configurations existantes, et silencieusement. Le profil n'existe que si des processus
    # sont effectivement declares.
    if not section:
        return None
    raw = section.get("process") or section.get("processes") or []
    if not raw:
        return None
    if isinstance(raw, dict):
        raw = [raw]
    declared = []
    for entry in raw:
        params = {k: v for k, v in entry.items() if k not in RESERVED_KEYS}
        if "tau_days" in entry:
            params["tau"] = float(entry["tau_days"]) * HOURS_PER_DAY
        if "scale_mm" in entry:
            params["scale"] = float(entry["scale_mm"]) * M_PER_MM
            params.pop("scale_mm", None)
        for _key in ("capacity", "reference"):
            if f"{_key}_mm" in entry:
                params[_key] = float(entry[f"{_key}_mm"]) * M_PER_MM
                params.pop(f"{_key}_mm", None)
        if isinstance(entry.get("k_mm_per_day"), (int, float)):
            # Conductivite donnee en nombre : mm/j vers m/h. Un nom de sortie du champ passe par `k`.
            params["k"] = float(entry["k_mm_per_day"]) * M_PER_MM / HOURS_PER_DAY
            params.pop("k_mm_per_day", None)
        if "smooth_mm" in entry:
            params["smooth"] = float(entry["smooth_mm"]) * M_PER_MM
            params.pop("smooth_mm", None)
        ceiling = entry.get("ceiling_mm_per_day")
        if isinstance(ceiling, str):
            # Nom d'une sortie du champ spatial, resolu plus tard contre les parametres du
            # troncon. Le champ travaille deja en metres par heure : aucune conversion.
            pass
        elif ceiling is not None:
            ceiling = float(ceiling) * M_PER_MM / HOURS_PER_DAY
        learn = tuple("tau" if k == "tau_days" else "ceiling" if k == "ceiling_mm_per_day" else k
                      for k in entry.get("learn", ()))
        declared.append(SoilProcess(layer=int(entry["layer"]), kind=str(entry["kind"]),
                                    form=str(entry["form"]), params=params, ceiling=ceiling,
                                    learn=learn))
    return SoilProfile(layers=int(section.get("layers", 3)), processes=tuple(declared))


def hydrotel_profile(krec) -> SoilProfile:
    """La déclaration qui reproduit Hydrotel, pour servir de départ et de test de fidélité.

    Couche 2 : sortie latérale de Darcy le long du versant. Couche 3 : percolation linéaire en
    teneur en eau, et AUCUNE sortie latérale. C'est tout le profil du clone.
    """
    return SoilProfile(layers=3, processes=(
        SoilProcess(layer=2, kind=KIND_LATERAL, form="BASE_LINEAR"),
        SoilProcess(layer=3, kind=KIND_PERCOLATION, form="PERC_LINEAR", params={"krec": krec}),
    ))
