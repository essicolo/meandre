"""Pilote : construit le modèle d'un territoire ou d'un domaine depuis la recette TOML,
l'entraîne, puis l'évalue sur la période tenue de côté. ETP de Penman-Monteith.

  python -m meandre run .runs/quebec/recipe.toml --region gasp --epochs 12
"""
import os
import sys

# GRAINE (2026-08-19). Les poids du NeRF etaient tires au HASARD a chaque
# entrainement : init_from_literature ne biaise que la derniere couche. Deux runs de
# la MEME recette ne partaient donc pas du meme modele. Mesure : la recette du champion
# rejouee rend 0.7283 a l'initialisation contre 0.7432 le 16 aout, soit 0.015 d'ecart
# AVANT le moindre pas de gradient. Toute experience tranchee sur un ecart plus petit
# que ce bruit ne vaut rien. ETL_SEED change le tirage pour mesurer la dispersion.
import random as _rnd
import numpy as _npseed
import torch as _tseed
_SEED = int(os.environ.get("ETL_SEED", "1234"))
_rnd.seed(_SEED); _npseed.random.seed(_SEED)
_tseed.manual_seed(_SEED); _tseed.cuda.manual_seed_all(_SEED)
print(f"[etl] graine = {_SEED}")
from dataclasses import replace as _dc_replace
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # racine du depot : meandre/run/pilot.py -> trois niveaux
sys.path.insert(0, os.getcwd())
try:
    sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import tomllib
import numpy as np
import torch
from meandre.model import HydroModel
from meandre.utils.recipe import apply_recipe as _apply_recipe
from meandre.training.trainer import Trainer, TrainingConfig, TrainingData
from meandre.utils.metrics import kge as kge_fn
from meandre.utils.state import HydroState
from meandre.run.territory_data import load_region
from meandre.utils import paths as _paths

REG = os.environ.get("ETL_REGION", "gasp").lower()
# DOMAINE (2026-10-13) : ETL_REGION accepte une liste separee par des virgules, ou `quebec` pour
# les quatorze territoires. Les reseaux sont fondus en un seul domaine (`province_data.load_domain`)
# et un seul champ spatial est appris pour tous ; REG devient le nom du domaine (ETL_DOMAINE_NOM).
TERRITORIES = ["abit", "cnda", "cndb", "cndc", "cndd", "cnde", "gasp", "labi", "mont", "outm", "outv", "sagu", "slno", "slso"]
REGS = TERRITORIES if REG == "quebec" else [x.strip() for x in REG.split(",") if x.strip()]
DOMAIN = len(REGS) > 1 or os.environ.get("ETL_DOMAINE", "0") == "1"
if DOMAIN:
    REG = os.environ.get("ETL_DOMAINE_NOM", "quebec").lower()
N_EPOCHS = int(os.environ.get("ETL_EPOCHS", "12"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# FICHIER DE RECETTE. Le defaut reste gasp-v4.toml, qui n'est plus une configuration
# regionale mais un sac d'hyperparametres communs : la region vient de ETL_REGION. Un
# fichier passe par ETL_CONFIG peut porter en plus une section [recette] dont les cles
# sont posees dans l'environnement AVANT toute lecture, sans jamais ecraser une variable
# deja posee. Un modele devient ainsi definissable par un fichier plutot que par le bloc
# de variables d'un script shell (inventaire du 2026-09-03).
BASE_CFG = os.environ.get("ETL_CONFIG", ".runs/quebec/recipe.toml")
# GARDE-FOU DE CONTENTION (2026-08-10) : deux entraînements simultanés sur la même carte
# passent de 450 s/époque à 4000-11000 s/époque (mesuré : un job de 3.5 h en prend 85).
# `pgrep` depuis un shell POSIX NE VOIT PAS les processus Windows — d'où le lancement en
# parallèle qui a coûté une nuit. Vérification par tasklist, contournable par ETL_FORCE=1.
if os.environ.get("ETL_FORCE", "0") != "1":
    import subprocess as _sp
    try:
        _out = _sp.run(["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV"],
                       capture_output=True, text=True, timeout=20).stdout
        _n = sum(1 for _l in _out.splitlines() if _l.lower().startswith('"python.exe"'))
    except Exception:
        _n = 0
    if _n > 2:
        raise SystemExit(f"[etl] REFUS : {_n} processus python déjà actifs (contention GPU). "
                         f"Attendre, ou forcer avec ETL_FORCE=1.")

CKPT = f".runs/quebec/checkpoints/best-{REG}-etl{os.environ.get('ETL_TAG', '')}.pt"   # ETL_TAG évite d'écraser les checkpoints de diagnostic

cfg = tomllib.load(open(BASE_CFG, "rb"))
# La recette du fichier est posee AVANT que le pilote ne lise quoi que ce soit. Ordre de
# priorite : variable d'environnement, puis fichier, puis defaut du code.
# [recette] : nom de la section d'avant le 2026-10-26, encore accepte.
_set_values = _apply_recipe(cfg.get("recipe") or cfg.get("recette"))
# Reglages declares du paquet (meandre/utils/settings.py), lus dans les sections du fichier.
from meandre.utils import settings as _settings
# OBSERVABLES DECLARES (etape 4, 2026-10-26) : les sections [observations.*] se traduisent en
# poids et modes de la perte, en un seul endroit verifie, AVANT la resolution des reglages.
from meandre import observations as _obs
cfg["loss"], cfg["training"], _other_observations, _obs_msg = _obs.translate(cfg.get("observations"), cfg.get("loss") or {}, cfg.get("training") or {})
for _sec, _kv in _other_observations.items():
    for _k, _v in _kv.items():
        if (cfg.get(_sec) or {}).get(_k, _v) != _v:
            raise SystemExit(f"[observations] {_sec}.{_k} declare deux fois avec deux valeurs")
        cfg.setdefault(_sec, {})[_k] = _v
for _m in _obs_msg:
    print(f"[observations] {_m}")
_file_settings = _settings.configure(cfg)
if _file_settings:
    print(f"[reglages] {len(_file_settings)} reglage(s) du paquet pris dans le fichier : {', '.join(_file_settings)}")
# PÉRIODES DÉCLARÉES (2026-10-09, R355) : `[period]` fixe l'entraînement, la validation et
# l'évaluation ; une variable d'environnement posée prime, comme pour [recette]. Motif : la
# fenêtre 2022-2024 contient les deux pires étés des vingt-cinq ans en Montérégie ; juger une
# variante sur elle seule, c'est la juger sur deux orages.
_per = cfg.get("period") or {}
if _per:
    if "train_end" in _per and "JOINT_SPLIT" not in os.environ:
        os.environ["JOINT_SPLIT"] = f"{_per['train_end']},{_per['val_start']},{_per['val_end']}"
    if "eval_start" in _per and "ETL_HELDOUT" not in os.environ:
        os.environ["ETL_HELDOUT"] = f"{_per['eval_start']},{_per['eval_end']}"
    print(f"[etl] periodes declarees : decoupage {os.environ.get('JOINT_SPLIT', 'standard')} | evaluation {os.environ.get('ETL_HELDOUT', '2022-01-01,2024-12-31')}")
if _set_values:
    print(f"[recette] {os.path.basename(BASE_CFG)} : {len(_set_values)} reglage(s) pose(s) "
          f"depuis le fichier : {', '.join(_set_values)}")
from meandre.training.loss import normalize_loss_section
lcfg = normalize_loss_section(cfg["loss"]); tcfg = cfg["training"]; mcfg = cfg["model"]
if "ETL_WSNOW" in os.environ:
    # seuils de fonte appris contre MOD10 (fonte à 0 jusqu'à Tmax+5.5 au banc freshet
    # = 2 semaines de retard ; la donnée entre par la loss, leçon pilote4b/4c)
    lcfg["w_snow"] = float(os.environ["ETL_WSNOW"])
    print(f"[etl] w_snow = {lcfg['w_snow']} (fonte supervisée MOD10)")
    if lcfg["w_snow"] > 0:
        # R24 (2026-08-21). Cette contrainte n'avait JAMAIS ete active : `with_forcing`
        # perdait `swe_obs` (dette #14). En la reparant on la rend effective, et l'audit
        # dit qu'elle pousse DANS LE MAUVAIS SENS : le modele voit +0.47 de fraction de
        # couverture de plus que MODIS en mars et +0.45 en avril, a 38 ecarts-times, donc
        # le terme lui demanderait d'ENLEVER de la neige et de fondre plus tot. Or GRACE
        # veut l'inverse (la reserve doit tenir jusqu'en mai) et CanSWE mesure un pic de
        # 238 mm quand le modele en a 121. MODIS mesure une reflectance et sous-estime la
        # neige sous couvert : OUTV est boise a 74 %, dont 32 % de coniferes.
        print("[etl] ATTENTION w_snow > 0 : contrainte MODIS neige effective depuis le "
              "correctif de with_forcing (dette #14).")
        print("      R24 : elle tire vers MOINS de neige en mars-avril, contre GRACE et "
              "CanSWE. Mettre ETL_WSNOW=0 tant que la cible n'est pas CanSWE (masse) "
              "plutot que MOD10 (couverture).")
for _key, _name in (("ETL_WKGE", "w_kge"), ("ETL_WMSE", "w_mse"), ("ETL_WPBIAS", "w_pbias"),
                   ("ETL_WLOGMSE", "w_log_mse"), ("ETL_WPEAK", "w_peak"),
                   # KGE DECOMPOSE (2026-09-20). Porte entier, le KGE melange calendrier,
                   # volume et amplitude en un nombre, et l'optimiseur ne peut pas choisir
                   # lequel reduire. Separes, les trois facteurs recoivent chacun leur poids.
                   # A cinq termes contre cinq, le banc de redondance mesure 2,8 % de manque
                   # moyen pour la version decomposee contre 14,2 % pour la recette en
                   # vigueur, dont l'angle mort principal, 48,2 %, est le soutien d'etiage.
                   ("ETL_WR", "w_r"), ("ETL_WBETA", "w_beta"), ("ETL_WGAMMA", "w_gamma"),
                   # TERME DE PICS PAR RAPPORT DES MAGNITUDES (2026-09-20). Le terme
                   # en ecart quadratique prefere un hydrogramme lisse sur sept jours a
                   # un hydrogramme net decale d'un jour, sur 78 % des stations : il paie
                   # le modele pour aplatir la ou on voulait le proteger. La forme par
                   # rapport ne prefere JAMAIS le lissage, sur 77 stations, trois seuils
                   # et trois durees.
                   ("ETL_WPEAKRATIO", "w_peak_ratio"),
                   # ETIAGE DIRECT (2026-10-01) : ecart absolu des logarithmes sur les jours
                   # sous le 30e centile observe, meme terme qu'au banc de sous-bassin.
                   ("ETL_WETIAGE", "w_low_flow"),
                   # VITESSE DE VIDANGE (2026-09-21). Seul terme dont la reponse a la
                   # partition entre ecoulement hypodermique et nappe n'est pas confondue
                   # avec le volume : 0,0001 contre 0,20 pour le terme de variations.
                   # Comme le volume est deja tenu par le biais et par le facteur beta, un
                   # terme qui y reagit s'y fait absorber. Sa specificite vaut 2,37 contre
                   # 1,58 pour le meilleur des autres, au prix d'une reponse brute 23 %
                   # plus faible.
                   ("ETL_WRECESS", "w_recession"),
                   # PART DE JOURS PLATS (2026-10-16, R382) : seul terme qui voie la platitude d'hiver.
                   ("ETL_WPLAT", "w_flat")):
    # Poids des termes de debit, exposes le 2026-09-05 : le balayage de neuf pertes du
    # meme jour a montre que le KGE dans la perte coute sept points de pointes et que la
    # perte sans lui ne degrade rien (R89). Il faut pouvoir l'eteindre a l'echelle
    # provinciale pour le verifier.
    if _key in os.environ:
        lcfg[_name] = float(os.environ[_key])
        print(f"[etl] {_name} = {lcfg[_name]}")
if "ETL_WDQLOG" in os.environ:
    # Variations journalieres en espace LOG : voit la platitude d'etiage, invisible au
    # terme absolu (R90). A poids 1.0 sur un sous-bassin sain il sur-corrige (pointes
    # 0.70 contre 0.83 au depart) ; a doser.
    lcfg["w_dq_log"] = float(os.environ["ETL_WDQLOG"])
    print(f"[etl] w_dq_log = {lcfg['w_dq_log']} (variations en log, etiage)")
if "ETL_WDQ" in os.environ:
    # Rapport des ecarts-types des variations journalieres (2026-09-05). Seul terme de la
    # perte qui punisse SYMETRIQUEMENT le plateau et la nervosite ; gamma, lui, compare
    # des ecarts-types de niveau qu'un plateau a la bonne moyenne satisfait.
    lcfg["w_dq"] = float(os.environ["ETL_WDQ"])
    print(f"[etl] w_dq = {lcfg['w_dq']} (variations journalieres)")
if "ETL_WFDC" in os.environ:
    # Soutien d'etiage Q20/Q50 : substitut d'indice d'ecoulement de base, seule prise sur
    # le CHEMIN de l'eau a partir des debits observes (R86).
    lcfg["w_fdc_low"] = float(os.environ["ETL_WFDC"])
    print(f"[etl] w_fdc_low = {lcfg['w_fdc_low']} (soutien d'etiage)")
if "ETL_WTWS" in os.environ:
    # GRACE (anomalie de stockage total). Actif par défaut à 0.2 via le fichier de
    # config ; on l'expose pour pouvoir mesurer ce qu'il apporte OU coûte, sa ligne de
    # base ayant été corrigée le 2026-08-10 (elle était calculée par tronçon de séquence).
    lcfg["w_tws"] = float(os.environ["ETL_WTWS"])
    print(f"[etl] w_tws override = {lcfg['w_tws']} (GRACE)")
if "ETL_WSWE" in os.environ:
    # CanSWE : masse du manteau mesuree au sol (R24). Cible distincte de MOD10, qui ne
    # mesure qu'une couverture. Le manteau simule vaut 0,77 du reseau au sol en mars sur
    # OUTV, et NEISIM 0,81 : l'ecart au reseau est partage par un modele independant.
    lcfg["w_swe_mass"] = float(os.environ["ETL_WSWE"])
    print(f"[etl] w_swe_mass = {lcfg['w_swe_mass']} (masse du manteau, CanSWE)")
if "ETL_WTWSCLIM" in os.environ:
    # Biais saisonnier GRACE par mois calendaire (R23). Premiere valeur jamais essayee
    # a 0.05 dans les configs : ce levier existe pour la balayer.
    lcfg["w_tws_clim"] = float(os.environ["ETL_WTWSCLIM"])
    print(f"[etl] w_tws_clim override = {lcfg['w_tws_clim']} (biais saisonnier GRACE)")
if "ETL_ET_MODE" in os.environ:
    # "level", "anomaly" ou "bassin". Le mode bassin ne compare que la MOYENNE du territoire :
    # mesure du 2026-09-22, MOD16 porte UNE direction independante sur 3150 nœuds, rapport de
    # participation 1,1, et son apport PROPRE au reste des observations vaut zero.
    lcfg["et_mode"] = os.environ["ETL_ET_MODE"]
    print(f"[etl] mode ET = {lcfg['et_mode']}")
if "ETL_WET" in os.environ:
    # mode appris : w_et(MOD16) est un DOUBLE ancrage (le module encode déjà MOD16,
    # biaisé +15-30 % à l'est vs bilan) — il poussait K_c à 1.07 malgré beta 0.78 (etl2)
    lcfg["w_et"] = float(os.environ["ETL_WET"])
    print(f"[etl] w_et override = {lcfg['w_et']}")

# Table du plafond par le materiau sous le sol (2026-11-16), `[soil.ceiling_from_materials] table`.
_cm_table = str(((cfg.get("soil") or {}).get("ceiling_from_materials") or {}).get("table", "")).replace("{DERIVES}", _paths.DERIVED_ROOT) or None
if DOMAIN:
    from meandre.run.province_data import load_domain
    _cd_table_d = str(((cfg.get("soil") or {}).get("ceiling_from_drainage") or {}).get("table", "")).replace("{DERIVES}", _paths.DERIVED_ROOT) or None
    r = load_domain(REGS, lcfg, device=DEVICE, schema_names=TERRITORIES, drainage_table=_cd_table_d, ceiling_table=_cm_table)
else:
    _cd_table = str(((cfg.get("soil") or {}).get("ceiling_from_drainage") or {}).get("table", "")).replace("{DERIVES}", _paths.DERIVED_ROOT) or None
    r = load_region(REG, lcfg, device=DEVICE, drainage_table=_cd_table, ceiling_table=_cm_table)
    _missing = _obs.missing(cfg.get("observations"), r["domain"].observations)
    if _missing:
        raise SystemExit("[observations] " + " ; ".join(_missing))
td, vd = r["train_data"], r["val_data"]
n_nodes = r["n_nodes"]


def _territories():
    """(nom, identifiants locaux des troncons, decalage, taille) de chaque territoire."""
    if DOMAIN:
        return r["parts_meta"]
    return [(REG, r["node_ids"], 0, n_nodes)]
print(f"[etl] {REG}: {n_nodes} nœuds, {r['n_gauges']} jauges")

# ETP : Penman-Monteith est la seule formule du modele. Une recette qui en demande une autre est
# refusee, plutot que de tourner sous une ETP qu'elle ne decrit pas.
_ETP_FORMULA = os.environ.get("ETL_ETP") or str((cfg.get("et") or {}).get("formula") or "penman")
if _ETP_FORMULA != "penman":
    raise SystemExit(f"ETP {_ETP_FORMULA!r} : seule l'ETP de Penman-Monteith est prise en charge")
FORCING = td.forcing

# ETL_SANS_PRELEV=1 : met les prelevements et rejets a ZERO. C'est le protocole de
# RENATURALISATION en miniature, et le seul moyen de comparer proprement avec/sans
# dans le code du jour -- comparer a un chiffre historique serait non apparie, le code
# ayant change entre-temps (conservation de la masse, graine, etc.).
# Rappel : pour que la renaturalisation ait un sens, le modele doit avoir ete CALE
# AVEC les prelevements. Sinon ses parametres les ont absorbes et les mettre a zero ne
# renaturalise rien.
_NO_WITHDRAWALS = _settings.get("withdrawals.disabled")


def _no_withdrawals(d):
    """Retourne une copie de d dont les prelevements sont nuls."""
    from meandre.routing.withdrawals import WithdrawalData
    # Le domaine provincial stocke les prelevements en creux : il a son propre scenario naturalise.
    if hasattr(d.withdrawals, "empty_like"):
        return _dc_replace(d, withdrawals=d.withdrawals.empty_like())
    return _dc_replace(d, withdrawals=WithdrawalData.zeros_like(d.withdrawals))


def with_forcing(d):
    # `swe_obs` MANQUAIT ICI du 2026-07-21 au 2026-08-21 (dette #14). Le defaut du
    # dataclass est None et `_need_snow` du trainer exige un tenseur, donc la perte
    # neige ne s'est jamais evaluee dans le pilote quebecois alors qu'il annonce
    # `w_snow = 0.3` a chaque run. Toute reconstruction manuelle d'un dataclass est un
    # piege de ce genre : preferer `dataclasses.replace`, qui ne peut rien oublier.
    return _dc_replace(d, forcing=FORCING)


td, vd = with_forcing(td), with_forcing(vd)
if _NO_WITHDRAWALS:
    td, vd = _no_withdrawals(td), _no_withdrawals(vd)
    print("[etl] PRELEVEMENTS ET REJETS MIS A ZERO (renaturalisation)")
else:
    _wsum = float(td.withdrawals.net.abs().sum()) if hasattr(td.withdrawals, "net") else None
    print(f"[etl] prelevements et rejets ACTIFS"
          + (f" (somme des |termes| = {_wsum:.0f})" if _wsum is not None else ""))

# Bornes des sorties du champ (2026-10-01) : `[field.bounds]` et cles z2/z3 de `[soil]`, que le
# pilote ne transmettait pas au modele.
from meandre.spatial.field_network import field_bounds_from_toml as _bornes_toml
_field_bounds = _bornes_toml(cfg)
if _field_bounds:
    print(f"[etl] bornes du champ prises du TOML : {_field_bounds}")
model = HydroModel(
    field_bounds=_field_bounds,
    n_nodes=n_nodes,
    n_territorial=r["territorial"].n_features,
    # Sous-pas du routage (2026-10-05) : 2 par defaut ; 24 rend le gradient du temps de
    # transfert sous 7,5 h (R241), exige par la tete du temps de transfert (R299).
    routing_substeps=_settings.get("routing.substeps"),
    # Largeur du champ spatial ([model] field_hidden, 256 par defaut) : la meme pour un
    # territoire et pour le Quebec entier, dont le champ partage sous-ajuste (R374).
    field_hidden=int(mcfg.get("field_hidden", 256)),
    n_forcing=6,
    use_frost_rankinen=bool(mcfg.get("use_frost_rankinen", True)),
    # CONFIGURATION DECLAREE (2026-09-30) : la porte de gel continue et le modulateur
    # phenologique entrent par le TOML, comme sur le banc de sous-bassin ou ils ont ete
    # etablis (registre R208 a R229). Sans ces sections, rien ne change.
    soil_frozen_gate=bool(cfg.get("soil", {}).get("frozen_gate_continuous", False)),
    use_phenology_modulator=bool(cfg.get("phenology", {}).get("enabled", False)),
    phenology=cfg.get("phenology"),
    column_theta_init_frac=float(mcfg.get("column_theta_init_frac", 0.9)),
    column_mode="hydrotel",
    melt_mode="degree_day",
    # Phase probabiliste (ETL_QUANTILE=1) : tete quantile K=6, offsets monotones
    # depuis la mediane = Q_sim -- le KGE du socle est PRESERVE par construction.
    # Pipeline etabli sur SLSO (memoire pipeline_final) : backbone GELE, w_quantile,
    # best_metric nll. Ici on le porte sur le pilote quebecois pour la 1.0.
    use_quantile_head=_settings.get("quantile.enabled"),
    use_temperature=False,
    # ETL_NO_LATENT : les codes latents sont par NOEUD, donc non transferables entre
    # regions (dimensions differentes). A desactiver pour un depart a chaud depuis le
    # champion d'une AUTRE region.
    use_latent_codes=(_settings.raw("spatial.no_latent_codes", "0") != "1"
                      and bool(mcfg.get("use_latent_codes", True))),
    latent_mode="additive",
    spatial_melt=bool(mcfg.get("spatial_melt", True)),
    # Mode de routage, cle routing_mode de [model]. Le defaut operator-lagged impose UN JOUR de delai a
    # chaque lac traverse (sortie calculee sur le stockage de la veille) ; en serie, les
    # lacs additionnent ces jours. Mesure du 2026-09-03 : mediane de 5 a 8 lacs en serie
    # au-dessus des stations d'abit, outm et cnde. "operator" (etage) n'a pas ce delai.
    routing_mode=mcfg.get("routing_mode", "operator-lagged"),
    predict_lake_params=bool(mcfg.get("predict_lake_params", True)),
    # ETL_COMPILE=0 : desactive torch.compile du sol. Necessaire la ou Triton est
    # absent (grappes de l'Alliance, 2026-09-01) ; la compilation n'apporte que de la
    # vitesse, jamais un resultat different.
    compile_soil=(bool(mcfg.get("compile_soil", True))
                  and os.environ.get("ETL_COMPILE", "1") == "1"),
    # AQUIFÈRE RESTITUANT (spec Essi 2026-07-28) : recharge -> réservoir lent par nœud,
    # vidange k_gw NeRF (prior = récessions MESURÉES des jauges). Banc partition :
    # krec 5e-5 + k_gw 0.068 = baseflow 24%, +0.07 KGE en inférence pure.
    use_aquifer=_settings.raw("groundwater.aquifer", "0") == "1",
).to(DEVICE)
lp = dict(cfg.get("literature_prior") or {})
lp.setdefault("K_c", 1.0)   # 1,0 neutre
model.spatial_encoder.init_from_literature(lp)
# PLATEFORME D'ANCRAGE. Hydrotel est un ENSEMBLE de 6 plateformes qui different par
# leurs PARAMETRES *et* par leurs FONCTIONS : les prefixes l'encodent, LN = Linacre
# (une seule, LN24HA) et MG = McGuinness (les cinq autres). Notre socle etait ancre sur
# LN24HA, la seule Linacre et la MOINS BONNE des six (0.7531 contre 0.8299 pour MG24HK).
# ETL_MEMBRE choisit la plateforme (occupation, fonte, noyau de versant).
_MEMBER = os.environ.get("ETL_MEMBRE", "LN24HA")
_PLATB = f"{_paths.PLATFORMS_ROOT}"
_PROJ_M = f"{_PLATB}/{_MEMBER}/{REG.upper()}_{_MEMBER}_2020"
if _MEMBER != "LN24HA":
    os.environ.setdefault("ETL_MELT_DIR", _PROJ_M)
    print(f"[etl] plateforme d'ancrage : {_MEMBER} ({_PROJ_M.split('/')[-1]})")

if _settings.raw("groundwater.krec_prior") is not None:
    # Deplace la CIBLE d'ancrage du champ krec (banc G4-G6 : la phase GRACE se repare
    # a krec ~5e-5..1e-4 avec la vanne non lineaire, pas a 2e-5). La moyenne du champ
    # reste ancree, la variation spatiale reste libre.
    _t = getattr(model.spatial_encoder, "_prior_targets", None) or {}
    _t["krec"] = float(_settings.raw("groundwater.krec_prior"))
    model.spatial_encoder._prior_targets = _t
    print(f"[etl] cible du prior krec -> {_t['krec']:.1e} m/h")
if _settings.raw("groundwater.water_table", "0") == "1":
    # Nappe libre a la place du reservoir restituant. Le banc du 2026-09-18 montre qu'un
    # reservoir lineaire ne peut pas tenir ensemble les 0,93 m de battement mesures et un
    # maximum un mois apres la fonte, et que l'extraction depuis la zone saturee est le
    # seul mecanisme qui creuse l'etiage estival de la nappe.
    def _water_table_exponent():
        """Exposant de vidange : valeur posee, ou MESUREE sur les hydrogrammes du territoire.

        `ETL_NAPPE_EXP=mesure` declenche l'ancrage. Il a ete etabli le 2026-09-20 qu'aucune
        covariable de terrain ne predit cet exposant, texture a -8 pour cent contre le temoin,
        socle a -22, relief a -26 : le faire sortir du champ spatial est condamne d'avance.
        Mais il se mesure sur les debits OBSERVES du territoire, par Brutsaert et Nieber, sans
        simulation et sans circularite, comme l'evapotranspiration de Linacre et les taux de
        fonte entrent deja par la loi des ancrages. Mesures du 2026-09-21 : 1,36 en Monteregie
        drainee, 2,06 au Saint-Laurent sud-ouest, 4,65 en Outaouais.
        """
        raw_value = _settings.raw("groundwater.exponent", "2.0")
        if raw_value.lower() not in ("mesure", "mesuré", "ancrage"):
            return float(raw_value)
        from meandre.data.recession_anchor import anchor_result as _ancrage

        a = _ancrage(td.q_obs.detach().cpu().numpy())
        state_label = "" if a.reliable else " (PEU DE STATIONS, defaut de Boussinesq conserve)"
        print(f"[etl] exposant de nappe MESURE sur {a.n_stations} stations : "
              f"{a.storage_exponent:.2f} (recession b = {a.recession_exponent:.2f}, "
              f"quartiles {a.etendue[0]:.2f} a {a.etendue[1]:.2f}){state_label}")
        return a.storage_exponent if a.reliable else 2.0

    _np = dict(sy=float(_settings.raw("groundwater.specific_yield", 0.05)),
               k_b=float(_settings.raw("groundwater.conductance", 2.0e-3)),
               z_riv=float(_settings.raw("groundwater.river_depth_m", 8.0)),
               h_ref=float(_settings.raw("groundwater.reference_head_m", 4.0)),
               e_frac=float(_settings.raw("groundwater.extraction_fraction", 0.35)),
               z_ext=float(_settings.raw("groundwater.extinction_depth_m", 9.0)),
               exponent=_water_table_exponent())
    model.vertical_column.enable_free_water_table(**_np)
    print(f"[etl] NAPPE LIBRE active : {_np}")
    if _settings.get("groundwater.river_depth_table"):
        # Profondeur du lit par tronçon (groundwater.river_depth_table, 2026-11-27) : encaissement mesuré sur le relief au lieu d'une valeur uniforme.
        from meandre.model import river_depth_at
        _bed, _bed_known = river_depth_at(td.node_coords, _settings.get("groundwater.river_depth_table"), _np["z_riv"])
        model.vertical_column.set_river_depth(_bed)
        print(f"[etl] profondeur du lit par troncon : {_bed_known} troncons sur {_bed.numel()} lus dans la table, mediane {float(_bed.median()):.1f} m, centiles 10 et 90 {float(_bed.quantile(0.1)):.1f} et {float(_bed.quantile(0.9)):.1f} m ; les autres a {_np['z_riv']:g} m")
# PROFIL DE SOL DECLARE (2026-09-20). Une section `[soil]` du TOML remplace les variables
# d'environnement ci-dessous, qui etaient dix-sept a s'etre accumulees. Elle est COMPLETE :
# une couche sans processus declare n'a pas de flux. Sans la section, rien ne change.
from meandre.vertical import soil_processes as _soil_proc

# `from_toml` rend None quand la section ne declare AUCUN processus, ce qui est le cas de
# toutes les configurations existantes : elles portent un `[soil]` pour les epaisseurs de
# couches et le repertoire de calage. Tester la presence de la SECTION au lieu de celle du
# PROFIL faisait planter chaque execution au demarrage (huit passes perdues la nuit du
# 2026-09-20). Le garde-fou contre un profil vide en avait cree un autre.
# ETL_SOIL_TOML=<fichier> : profil de sol pris dans un fichier a part, comme le banc
# (MEANDRE_BANC_SOIL_TOML), pour eprouver un profil sans dupliquer toute la recette.
_soil_cfg = cfg.get("soil")
if os.environ.get("ETL_SOIL_TOML"):
    with open(os.environ["ETL_SOIL_TOML"], "rb") as _fs:
        _soil_cfg = tomllib.load(_fs).get("soil")
    print(f"[etl] profil de sol lu dans {os.environ['ETL_SOIL_TOML']}")
_profile = _soil_proc.from_toml(_soil_cfg)
if _profile is not None:
    model.vertical_column.declare_soil_profile(_profile)
    print(f"[etl] profil de sol declare : {_profile.layers} couches, "
          f"{len(_profile.processes)} processus")
    for _pr in _profile.processes:
        print(f"[etl]   {_pr.describe()}")

if _settings.raw("snow.wet_bulb_threshold") is not None:
    # Partage pluie-neige au BULBE HUMIDE (generalisation du seuil, remarque d'Essi
    # sur R35) : un seuil unique en Twb remplace le seuil AIR par region. Sur nos 6
    # regions, le Twb equivalent au +0.3 air d'OUTV tient dans [-1.0, -0.7].
    model.vertical_column.split_mode = "wet_bulb"
    model.vertical_column.t_neige_seuil = float(_settings.raw("snow.wet_bulb_threshold"))
    print(f"[etl] partage pluie/neige au BULBE HUMIDE, seuil Twb "
          f"{float(_settings.raw('snow.wet_bulb_threshold')):+.2f} degres (Stull 2011, e_a du forcage)")
if _settings.raw("snow.seasonal_melt_amplitude") is not None:
    # Modulation saisonniere du facteur de fonte (R32). Un degre-jour constant absorbe
    # le cycle annuel de radiation ; cale sur la crue, il fond trop en novembre-decembre
    # -- le deficit mesure (accumulation 58 % de CanSWE, fonte de coeur d'hiver juste).
    # s(j) = 1 + amp*sin(2*pi*(j-81)/365), moyenne annuelle 1. amp=0 = clone fidele.
    _msa = float(_settings.raw("snow.seasonal_melt_amplitude"))
    model.vertical_column.melt_seasonal_amp = _msa
    print(f"[etl] fonte SAISONNIERE : amplitude {_msa} "
          f"(decembre x{1-_msa:.2f}, juin x{1+_msa:.2f}, moyenne annuelle inchangee)")
if _settings.get("snow.diurnal_melt"):
    model.vertical_column.melt_diurnal = True
    print("[etl] fonte au DEGRE-JOUR DIURNE : partie positive de T(t) - seuil sur un cycle sinusoidal entre tmin et tmax")
# CE QUE LE MODELE PORTE REELLEMENT (2026-09-30, audit avant Narval) : une ligne par piece
# declaree, lue sur l'objet construit et non sur la configuration, pour que le journal
# dise ce qui est pose et non ce qui etait demande.
_vc = model.vertical_column
_ph_mod = getattr(model, "phenology_modulator", None)
print("[etl] pieces declarees : "
      f"phenologie={'active, mode ' + str(getattr(_ph_mod, 'mode', '?')) + ', classes ' + str(getattr(model, 'phenology_classes', None)) if _ph_mod is not None else 'inactive'} | "
      f"porte de gel continue={bool(getattr(getattr(_vc, 'soil', None), 'frozen_gate_continuous', False))} | "
      f"schema semi-implicite={bool(getattr(getattr(_vc, 'soil', None), 'semi_implicite', False))} | "
      f"GRACE en forme={os.environ.get('ETL_TWS_FORME', str(int(tcfg.get('tws_shape_only', 0)))) == '1'}")
print("[etl] ETP : Penman-Monteith")
# krec LIBRE veut dire krec APPRIS PAR LE CHAMP, donc ancre comme les autres sorties
# (Essi, 2026-08-22 : « krec devrait etre dans le nerf »). Sans ancrage il n'a que le
# debit pour juge, et le debit seul le pousse a zero (R11). Le prior tient la MOYENNE du
# champ en espace log et laisse la variation spatiale libre -- meme traitement que k_gw.
# Inutile quand krec est impose : la sortie du NeRF n'est alors pas utilisee, le calage
# etant fusionne par-dessus dans la colonne.
if _settings.raw("groundwater.free_recession", "0") == "1" and _settings.raw("groundwater.krec_frozen") is None:
    model.spatial_encoder.prior_on_krec = True
    print("[etl] krec APPRIS par le champ, moyenne ancree par le prior physique "
          "(cible 2e-5 m/h, ~34 % de debit de base ; le calage Hydrotel donne 1.3e-7)")

if _settings.raw("groundwater.krec") is not None:
    import math as _mk
    _kv = float(_settings.raw("groundwater.krec"))
    model.spatial_encoder.set_uniform_krec(_kv)
    print(f"[etl] krec pose UNIFORME -> {_kv:.0e} m/h (mode degrade : annule la "
          f"variation spatiale du champ, reserve aux bancs)")
    # ETL_KREC_GEL=1 : la recharge est un LIVRABLE, pas un bouton de calage. Le débit
    # seul la pousse aux extrêmes (banc du 2026-08-19 : à 5e-5 la nappe fournit 69 % du
    # débit et le KGE tombe à 0.589 ; à 1e-4 il devient négatif). Quand on la pose à une
    # valeur choisie pour des raisons PHYSIQUES, il faut la geler, sinon l'apprentissage
    # la déplace et on ne sait plus ce qu'on a mesuré.
    if _settings.raw("groundwater.krec_frozen", "0") == "1":
        model.spatial_encoder.freeze_krec()
        print(f"[etl] krec GELÉ à {_kv:.1e} (sortie exclue de l'apprentissage)")
# GEOMETRIE DU LIT (2026-09-22). Le modele n'en avait aucune : sa table des tronçons ne porte
# que l'identifiant, les coordonnees, un drapeau de lac et l'ordre topologique. Sans largeur ni
# pente par nœud, aucune profondeur d'eau ne se calcule, le coefficient de Manning sort du
# champ spatial sans que rien ne le lise, et l'altimetrie satellitaire reste inutilisable. Le
# projet Hydrotel fournit pourtant la largeur par tronçon depuis toujours.
if "ETL_MELT_DIR" in os.environ:
    _fw = os.path.join(os.environ["ETL_MELT_DIR"], "physio", "troncon_width_depth.csv")
    if os.path.exists(_fw):
        import pandas as _pdw

        _tw = _pdw.read_csv(_fw, sep=";", skipinitialspace=True)
        _lg = torch.tensor(_tw.iloc[:, 2].to_numpy(dtype="float32"), device=DEVICE)
        if _lg.numel() >= n_nodes:
            td.graph.reach_width_m = _lg[:n_nodes].clamp(min=1.0)
            print(f"[etl] largeur de tronçon chargee : mediane "
                  f"{float(td.graph.reach_width_m.median()):.0f} m")
    else:
        print(f"[etl] pas de geometrie de lit : {os.path.basename(_fw)} absent")
    # La pente par nœud vient du calage, seule source qui en porte une ; elle sert deja au
    # sol. Sans elle la loi de Manning n'a pas de gradient hydraulique.
    try:
        from meandre.adapters.physitel.hydrotel_calib import load_calibrated_soil as _lcs_pente

        _csp = _lcs_pente(os.environ["ETL_MELT_DIR"], r["node_ids"], 0.15, device=DEVICE)
        td.graph.node_slope = _csp["slope"].float().clamp(min=1e-5)
        print(f"[etl] pente de tronçon chargee : mediane "
              f"{float(td.graph.node_slope.median()):.4f}")
    except Exception as _e_p:
        print(f"[etl] pente de tronçon non chargee : {type(_e_p).__name__}")

if "ETL_MELT_DIR" in os.environ:
    # fonte RÉGIONALE calée (taux+seuils plateforme), NeRF mscale module autour.
    # A/B inférence 2026-07-25 : +0.149 KGE sur checkpoint gasp (v7 : +0.088 entraîné).
    from meandre.adapters.physitel.hydrotel_calib import load_melt_nodes
    _mp = load_melt_nodes(os.environ["ETL_MELT_DIR"], r["node_ids"], device=DEVICE)
    model.vertical_column.set_melt_params(_mp)
    print(f"[etl] fonte régionale ancrée ({os.environ['ETL_MELT_DIR'].split('/')[-1]}) | "
          f"taux méd {float(_mp['taux_c'].median()):.1f}/{float(_mp['taux_f'].median()):.1f}/{float(_mp['taux_d'].median()):.1f}")

# OCCUPATION DU SOL de PHYSITEL (défaut ON depuis le 2026-08-10). Sans elle, la
# physique reçoit 0 % de forêt, 0 % d'eau libre, 0 % d'imperméable et 0 % de milieu
# humide : tout le Québec en classe DÉCOUVERT (la plus fondante), fse=fsi=0, et une
# phénologie unique. Mesuré sur OUTV à intrants identiques et paramètres figés :
# r réseau 0.526 -> 0.896, KGE aux jauges 0.482 -> 0.749.
_flat = f"{_paths.PLATFORMS_ROOT}/LN24HA"
_pl = os.environ.get("ETL_MELT_DIR") or f"{_flat}/{REG.upper()}_LN24HA_2020"
try:
    from meandre.adapters.physitel.hydrotel_calib import (load_land_cover, load_wetlands,
                                             load_phenology)
    _WET = ("wet_a_raw", "wet_dra_fr_raw", "wetdnor_raw", "wetdmax_raw", "wet_vol_init_raw", "frac_raw")
    if DOMAIN or "ETL_MELT_DIR" in os.environ:
        # Province, ou plateforme d'ancrage imposee : lecture directe du projet (chemin historique).
        _all = r["land_cover"] if DOMAIN else {**load_land_cover(_pl, r["node_ids"], device=DEVICE), **load_wetlands(_pl, r["node_ids"], device=DEVICE)}
    else:
        # Territoire seul : l'occupation vient du domaine (adaptateur PHYSITEL, 2026-10-26).
        _all = r["domain"].land_cover or {}
    _lc = {k: v.to(DEVICE) for k, v in _all.items() if k not in _WET}
    # SURFACES IMPERMEABLES MESUREES (2026-10-30, R455) : en domaine, province_data les pose.
    if _settings.get("land_cover.impervious_table") and not DOMAIN:
        from meandre.adapters.physitel import measured_impervious as _measured_impervious
        _new = _measured_impervious(REG, r["node_ids"], _settings.get("land_cover.impervious_table").replace("{DERIVES}", _paths.DERIVED_ROOT))
        _old = _lc["f_urban_raw"].detach().cpu().numpy().astype(float)
        _lc["f_urban_raw"] = torch.as_tensor(np.where(np.isfinite(_new), _new, _old), dtype=_lc["f_urban_raw"].dtype, device=DEVICE)
        print(f"[etl] surfaces imperméables mesurées : {int(np.isfinite(_new).sum())} tronçons sur {len(_new)}, moyenne {float(np.nanmean(_new)):.3f} contre {float(_old.mean()):.3f} pour PHYSITEL")
    _mh = {k: v.to(DEVICE) for k, v in _all.items() if k in _WET}
    _lc.update(_mh)
    model.vertical_column.set_land_cover(_lc)
    # En domaine, le calendrier du premier projet : ceux des projets ne different que d'un jour.
    _ph = r["phenology"] if DOMAIN else (load_phenology(_pl) if "ETL_MELT_DIR" in os.environ else r["domain"].phenology)
    model.vertical_column.set_phenology(_ph or None)
    if _ph:
        print(f"[etl] phénologie du projet : {len(_ph)} classes "
              f"(racines conifères {_ph['conifers'][2][0]:.2f} m, codé en dur 1.00)")
    if _mh:
        _wa = _mh["wet_a_raw"]
        print(f"[etl] milieux humides isolés : {int((_wa > 0).sum())} tronçons | "
              f"aire méd {float(_wa[_wa > 0].median()):.2f} km² (module jamais actif avant le 10 août)")
    print(f"[etl] occupation PHYSITEL : forêt {float(_lc['f_forest_raw'].mean()):.3f} "
          f"(conif {float(_lc['f_forest_conifer_raw'].mean()):.3f}) | "
          f"eau {float(_lc['f_water_raw'].mean()):.3f} | "
          f"imperméable {float(_lc['f_urban_raw'].mean()):.3f} | "
          f"humide {float(_lc['f_wetland_raw'].mean()):.3f}")
except Exception as _e:
    print(f"[etl] AVERTISSEMENT occupation du sol NON chargée ({type(_e).__name__}: {_e}) "
          f"-> la physique verra 0 % de forêt et 0 % d'eau")


# ASSEMBLAGE (promu par défaut le 2026-08-09) : le module de lac recevait l'aire de
# DRAINAGE au lieu de la surface d'eau libre (facteur 66 sur outv). Mesuré +0.015 en
# tenu de côté, gain survivant au réentraînement. Désactivable par ETL_LAKE_AREA=0.
# La pièce vit dans recette.py pour que les DIAGNOSTICS l'appliquent aussi : ils ne
# le faisaient pas, et le champion y ressortait à 0.7591 au lieu de 0.7880.
from meandre.run.execution_pieces import set_lake_area_from_hydrolakes
if not DOMAIN:
    set_lake_area_from_hydrolakes(model, REG, td.territorial.get_physical("area_km2_local"), n_nodes)
    _lm = model._lake_area_km2[td.graph.is_lake.bool().cpu()]
    print(f"[etl] surface de lac : med {float(_lm.median()):.2f} km2")
# BORNES DE CONDUCTIVITE PAR TRONCON (2026-10-08, R349) : `[field.texture_bounds]` du TOML,
# conductivite de texture SIIGSOL (repli PHYSITEL) par couche, bornes a `factor` autour ; le
# champ ne peut plus apprendre les conductivites a l'envers de la pedologie. ETL_TEXTURE_BOUNDS
# (0 ou facteur) surcharge le TOML.
_tb = dict((cfg.get("field") or {}).get("texture_bounds") or {})
if os.environ.get("ETL_TEXTURE_BOUNDS"):
    _tb = {"enabled": float(os.environ["ETL_TEXTURE_BOUNDS"]) > 0, "factor": float(os.environ["ETL_TEXTURE_BOUNDS"]) or _tb.get("factor", 3.0)}
# Sous priors par troncon, les bornes de texture restent posees : elles definissent les valeurs du
# modele charge que l'adoption conserve ; la branche du prior prend ensuite le relais dans le champ.
if _tb.get("enabled", False):
    from meandre.adapters.physitel.texture_bounds import texture_conductivity as _tcond, bounds_from_texture as _tbornes
    from meandre.spatial.field_network import FIELD_BOUNDS as _FB
    # Domaine (2026-10-16) : textures lues territoire par territoire, dans l'ordre du domaine.
    _tx = r["domain"].texture_conductivity
    if _tx is None:
        raise RuntimeError("[field.texture_bounds] demande les conductivites de texture, que l'adaptateur n'a pas pu charger : voir les lignes « conductivite de texture non chargee » plus haut (le 2026-11-10 sur Narval : paquet nuee absent du venv)")
    _fac = float(_tb.get("factor", 3.0))
    for _c in [int(x) for x in _tb.get("layers", [1, 2, 3])]:
        _nm = f"K_sat_{_c}"
        _lo, _hi = _tbornes(_tx[_nm], _fac, _FB[_nm][0], _FB[_nm][1])
        model.spatial_encoder.set_node_bounds(_nm, torch.tensor(_lo), torch.tensor(_hi))
    _src = _tx["source"]
    print(f"[etl] bornes de conductivite par troncon (facteur {_fac:g}) : siigsol {int((_src == 'siigsol').sum())}, physitel {int((_src == 'physitel').sum())}, aucune {int((_src == 'aucune').sum())} | K_sat_1 texture med {float(np.nanmedian(_tx['K_sat_1'])):.2f} m/j")
# PLAFOND DE PERCOLATION PAR LA TEXTURE (2026-10-09) : `[soil.ceiling_from_texture]`, cles
# `ratio` (sans dimension) et `layer`. Le plafond de la percolation vers la nappe vaut
# ratio x conductivite de Saxton et Rawls de la couche declaree, par troncon : la
# percolation sous gradient unitaire est bornee par la conductivite verticale du sous-sol.
# La valeur de matrice de Saxton et Rawls depasse la conductivite effective de deux a trois
# ordres de grandeur, d'ou le rapport unique. Passes avant du 9 octobre : la perte prefere
# 0,5 mm/j en Monteregie (texture 0,69 m/j) et 2 mm/j en Outaouais (1,95 m/j).
# Le rapport se declare dans [soil.ceiling_from_texture] ; absent ou 0, pas de plafond.
_ct = dict((cfg.get("soil") or {}).get("ceiling_from_texture") or {})
if float(_ct.get("ratio", 0) or 0) > 0 and getattr(model.vertical_column, "soil_profile", None) is not None:
    from dataclasses import replace as _rempl
    from meandre.adapters.physitel.texture_bounds import texture_conductivity as _tcond2
    _tx2 = _tcond2(_paths.data_path("quebec", f"{REG}.duckdb"), n_nodes, f"{_paths.DATA_ROOT}/quebec/territorial-raw-QC.parquet", REG)
    _ks = _tx2[f"K_sat_{int(_ct.get('layer', 3))}"]
    _sp = model.vertical_column.soil_profile
    _procs = []
    for _pr in _sp.processes:
        if _pr.kind == "percolation" and isinstance(_pr.ceiling, (int, float)):
            _pl = np.where(np.isfinite(_ks), float(_ct["ratio"]) * _ks / 24.0, float(_pr.ceiling))
            _pr = _rempl(_pr, ceiling=torch.tensor(_pl, dtype=torch.get_default_dtype(), device=DEVICE))
            print(f"[etl] plafond de percolation par la texture (couche {int(_ct.get('layer', 3))}, rapport {float(_ct['ratio']):.3g}) : "
                  f"mediane {np.median(_pl) * 24000:.2f} mm/j, 10e-90e centiles {np.quantile(_pl, 0.1) * 24000:.2f}-{np.quantile(_pl, 0.9) * 24000:.2f} mm/j, "
                  f"{int(np.isfinite(_ks).sum())}/{n_nodes} troncons avec texture")
        _procs.append(_pr)
    model.vertical_column.soil_profile = type(_sp)(layers=_sp.layers, processes=tuple(_procs))
# PLAFOND DE PERCOLATION PAR LA CLASSE DE DRAINAGE (2026-10-12) : `[soil.ceiling_from_drainage]`,
# cles `table` (parquet region, troncon, drainage, couv_drainage ; classe de 1, tres rapidement,
# a 7, tres mal draine), `intercept` et `slope` de log10(plafond en mm/j) = intercept + slope x
# classe, `min_mm_per_day` et `max_mm_per_day`. Une seule regle pour tout le Quebec, ajustee
# sur le plafond prefere par station des passes avant (R370) ; un troncon sans classe garde le
# plafond declare du processus. Sans la section, pas de plafond par classe.
_cd = dict((cfg.get("soil") or {}).get("ceiling_from_drainage") or {})
if _cd and getattr(model.vertical_column, "soil_profile", None) is not None:
    from dataclasses import replace as _rempl
    import pandas as _pdd
    _dr = np.full(n_nodes, np.nan)
    if r["domain"].drainage_class is not None:
        _dr[:] = r["domain"].drainage_class
    _sp = model.vertical_column.soil_profile
    _procs = []
    _mm = np.clip(10 ** (float(_cd["intercept"]) + float(_cd["slope"]) * _dr), float(_cd["min_mm_per_day"]), float(_cd["max_mm_per_day"]))
    _substratum_k = None
    for _pr in _sp.processes:
        if _pr.kind == "percolation" and isinstance(_pr.ceiling, str):
            # PLAFOND APPRIS AUTOUR DE LA REGLE (2026-11-16) : le processus lit une sortie du champ
            # (`ceiling_mm_per_day = "k_sub"`) ; la regle ne fournit que le centre du prior
            # (`priors.k_sub_center = "drainage"`), `default_mm_per_day` hors classe.
            if "default_mm_per_day" not in _cd:
                raise ValueError("[soil.ceiling_from_drainage] : un plafond lu dans le champ demande default_mm_per_day pour les troncons sans classe")
            _substratum_k = np.where(np.isfinite(_dr), _mm, float(_cd["default_mm_per_day"])) / 24000.0
            print(f"[etl] plafond de percolation lu dans le champ ({_pr.ceiling}) ; regle de drainage comme centre : mediane {np.median(_substratum_k) * 24000:.2f} mm/j, "
                  f"{int(np.isfinite(_dr).sum())}/{n_nodes} troncons avec classe, les autres a {float(_cd['default_mm_per_day']):.2f} mm/j")
        if _pr.kind == "percolation" and isinstance(_pr.ceiling, (int, float)):
            _decl = float(_pr.ceiling)
            _pl = np.where(np.isfinite(_dr), _mm / 24000.0, _decl)
            _substratum_k = _pl if _substratum_k is None else _substratum_k
            _pr = _rempl(_pr, ceiling=torch.tensor(_pl, dtype=torch.get_default_dtype(), device=DEVICE))
            print(f"[etl] plafond de percolation par la classe de drainage : mediane {np.median(_pl) * 24000:.2f} mm/j, "
                  f"10e-90e centiles {np.quantile(_pl, 0.1) * 24000:.2f}-{np.quantile(_pl, 0.9) * 24000:.2f} mm/j, "
                  f"{int(np.isfinite(_dr).sum())}/{n_nodes} troncons avec classe, les autres au plafond declare {_decl * 24000:.2f} mm/j")
        _procs.append(_pr)
    # CONDUCTIVITE DU SUBSTRATUM (2026-10-27) : un processus qui declare `conductivity = "substratum"`
    # recoit la meme conductivite par troncon que le plafond, tiree de la classe de drainage ; sa
    # courbe K(theta) est reechelonnee pour la valoir a saturation. Aucun facteur pose a la main.
    _resolved_procs = []
    for _pr in _procs:
        if _pr.params.get("conductivity") == "substratum":
            if _substratum_k is None:
                raise ValueError("conductivity = \"substratum\" demande un processus de percolation a plafond declare, dont la regle de drainage fournit la conductivite")
            _pr = _rempl(_pr, params={**_pr.params, "conductivity": torch.tensor(_substratum_k, dtype=torch.get_default_dtype(), device=DEVICE)})
            print(f"[etl] couche {_pr.layer} {_pr.kind} {_pr.form} : conductivite du substratum par troncon (classe de drainage), mediane {np.median(_substratum_k) * 24000:.2f} mm/j")
        # FORME PAR CLASSE DE DRAINAGE (2026-10-28, R432) : `drainage_select = "poor"` garde le
        # processus sur les troncons dont la classe depasse `drainage_threshold` (drainage.class_threshold, 4,5 par defaut :
        # classes 5 a 7, imparfaitement a tres mal draine), `"good"` sur les autres et sur les
        # troncons sans classe ; la part (`share`) vaut 1 ou 0 par troncon.
        _select = _pr.params.get("drainage_select")
        if _select is not None:
            _class_threshold = float(_pr.params.get("drainage_threshold", _settings.get("drainage.class_threshold")))
            _poorly_drained = np.isfinite(_dr) & (_dr > _class_threshold)
            _share = _poorly_drained if _select == "poor" else ~_poorly_drained
            _pr = _rempl(_pr, params={**_pr.params, "share": torch.tensor(_share.astype(np.float32), device=DEVICE)})
            print(f"[etl] couche {_pr.layer} {_pr.kind} {_pr.form} : drainage_select={_select}, actif sur {int(_share.sum())}/{n_nodes} troncons (classe {'>' if _select == 'poor' else '<='} {_class_threshold:g})")
        _resolved_procs.append(_pr)
    model.vertical_column.soil_profile = type(_sp)(layers=_sp.layers, processes=tuple(_resolved_procs))
    if _settings.get("groundwater.percolation_ceiling") == "none":
        print("[etl] groundwater.percolation_ceiling = none : le plafond de percolation ci-dessus est IGNORE par la boucle du sol (Darcy seul, borne par le roc)")
# PLAFOND PAR LE MATERIAU SOUS LE SOL (2026-11-16) : `[soil.ceiling_from_materials]`, cle `table`
# (parquet region, troncon, plafond_mm_j, construit par builders/substratum_ceiling depuis des
# conductivites declarees). Exclusif de la regle de drainage. Un processus de percolation a plafond
# numerique recoit la valeur par troncon ; un plafond lu dans le champ (« k_sub ») la recoit comme
# centre de son prior (`priors.k_sub_center = "materials"`). Valeurs tenues dans les bornes de
# securite du prior, le nombre de troncons ramenes est imprime.
_cm = dict((cfg.get("soil") or {}).get("ceiling_from_materials") or {})
if _cm and getattr(model.vertical_column, "soil_profile", None) is not None:
    if _cd:
        raise ValueError("[soil.ceiling_from_materials] et [soil.ceiling_from_drainage] sont exclusifs")
    from dataclasses import replace as _rempl
    _cmm = r["domain"].substratum_ceiling_mm_per_day
    if _cmm is None or not np.isfinite(np.asarray(_cmm)).all():
        raise ValueError("[soil.ceiling_from_materials] : la table ne couvre pas tous les troncons du domaine")
    _lo, _hi = (float(x) * 24000.0 for x in _settings.get("priors.safety_k_sub"))
    _cmm = np.asarray(_cmm, dtype=float)
    _clipped = int(((_cmm < _lo) | (_cmm > _hi)).sum())
    _substratum_k = np.clip(_cmm, _lo, _hi) / 24000.0
    _sp = model.vertical_column.soil_profile
    _procs = []
    for _pr in _sp.processes:
        if _pr.kind == "percolation" and isinstance(_pr.ceiling, (int, float)):
            _pr = _rempl(_pr, ceiling=torch.tensor(_substratum_k, dtype=torch.get_default_dtype(), device=DEVICE))
        _procs.append(_pr)
    model.vertical_column.soil_profile = type(_sp)(layers=_sp.layers, processes=tuple(_procs))
    print(f"[etl] plafond de percolation par le materiau sous le sol : mediane {np.median(_substratum_k) * 24000:.2f} mm/j, "
          f"10e-90e centiles {np.quantile(_substratum_k, 0.1) * 24000:.3f}-{np.quantile(_substratum_k, 0.9) * 24000:.1f} mm/j, "
          f"{_clipped} troncons ramenes dans [{_lo:.3f}, {_hi:.0f}] mm/j")
# ASSEMBLAGE (promu par défaut le 2026-08-09) : Hydrotel étale la production au VERSANT
# par son hydrogramme géomorphologique (<=10 j) avant le canal ; méandre livrait tout le
# jour même. Mesuré : r réseau contre Hydrotel 0.335 -> 0.470, +0.027 aux jauges en
# inférence pure. Désactivable par ETL_HGM=0.
# NOYAU DE VERSANT D'HYDROTEL (cache .hgm du projet) : etale la production laterale
# comme le C++ (convolution <=10 j, onde cinematique pixel par pixel precalculee).
# Sans lui, l'eau du jour J arrive au troncon le jour J et les tetes de bassin
# decorrelaient d'Hydrotel (r 0.27-0.31 quotidien). En inference sur le champion :
# +0.027 aux jauges. Ici : ACTIF PENDANT L'ENTRAINEMENT, pour que le reseau
# n'apprenne plus a compenser l'etalement manquant.
from meandre.adapters.physitel.hgm_loader import read_hgm
_projh = _PROJ_M
if _MEMBER == "LN24HA" and r["domain"].hgm_kernel is not None:
    _K = r["domain"].hgm_kernel
elif DOMAIN:
    _Ks = [read_hgm(f"{_PLATB}/{_MEMBER}/{_name.upper()}_{_MEMBER}_2020", _ids) for _name, _ids, _o, _n in _territories()]
    _L = max(k.shape[1] for k in _Ks)
    _K = np.concatenate([np.pad(k, ((0, 0), (0, _L - k.shape[1]))) for k in _Ks], axis=0)
elif False:
    _K = r["domain"].hgm_kernel
else:
    _K = read_hgm(_projh, r["node_ids"])
model.set_hgm_kernel(torch.tensor(_K, device=DEVICE))
import numpy as _nph
print(f"[etl] noyau HGM actif : jour0 med {float(_nph.median(_K[:,0])):.2f}, L={_K.shape[1]}")
# ASSEMBLAGE (promu par défaut le 2026-08-09) : loi de tarage Q = c·h^k calibrée du
# troncon.trl, que le lecteur PHYSITEL jetait. Fidélité des tronçons-lacs 0.202 -> 0.669.
# Désactivable par ETL_LAKE_TRL=0.
# LACS D'HYDROTEL depuis troncon.trl : surface d'eau + loi de tarage calibree
# Q = c*h^k (le parseur historique JETAIT c et k et lisait la surface comme une
# largeur). k_lake = c/A, beta = k. Impose HORS gradient (surcharge de lake_params).
from pathlib import Path as _Pl
import numpy as _npl
_surf = _npl.full(n_nodes, _npl.nan); _c = _npl.full(n_nodes, _npl.nan); _k = _npl.full(n_nodes, _npl.nan)
for _name, _ids, _o, _n in _territories():
    if r["domain"].lake_geometry is not None:
        _lg = r["domain"].lake_geometry
        _surf[:], _c[:], _k[:] = _lg["area_km2"].numpy(), _lg["k"].numpy(), _lg["beta"].numpy()
        break
    _pt = _Pl(f"{_paths.PLATFORMS_ROOT}/LN24HA/{_name.upper()}_LN24HA_2020/physitel/troncon.trl")
    _lgn = [l.strip() for l in _pt.read_text(encoding="latin-1").splitlines() if l.strip()]
    _dl = {}
    for _l in _lgn[3:]:
        _t = _l.split()
        if int(_t[1]) != 1:
            _ptr = 4 + int(_t[3])
            # BLOC LAC = (surface en m2, profondeur moyenne en m, coefficient c, exposant k),
            # la lecture etablie par R60 (physitel_loader.py) ; surface rendue en km2.
            _dl[int(_t[0])] = (float(_t[_ptr]) / 1e6, float(_t[_ptr+2]), float(_t[_ptr+3]))
    _idxl = {int(i): _o + j for j, i in enumerate(_ids)}
    for _tid, (_s2, _c2, _k2) in _dl.items():
        if _tid in _idxl:
            _surf[_idxl[_tid]], _c[_idxl[_tid]], _k[_idxl[_tid]] = _s2, _c2, _k2
_lake_b = td.graph.is_lake.bool().cpu().numpy()
_cv = _npl.isfinite(_surf) & _lake_b & (_surf > 0)
_cvt = torch.tensor(_cv, device=DEVICE)
# Lacs sans loi de tarage : valeurs declarees de [routed_lakes] (k_default, beta_default, area_km2_default).
_ktl = torch.tensor(_npl.nan_to_num(_npl.where(_cv, _c / _npl.clip(_surf*1e6, 1, None), _npl.nan), nan=float(_settings.get("routed_lakes.k_default"))),
                    dtype=torch.float32, device=DEVICE)
_btl = torch.tensor(_npl.nan_to_num(_k, nan=float(_settings.get("routed_lakes.beta_default"))), dtype=torch.float32, device=DEVICE)
_olp = model.spatial_encoder.lake_params
def _lp_trl(*a, _o=_olp, **kw):
    kk3, bb3 = _o(*a, **kw)
    return torch.where(_cvt, _ktl, kk3), torch.where(_cvt, _btl, bb3)
model.spatial_encoder.lake_params = _lp_trl
model.set_lake_area(torch.tensor(_npl.where(_cv, _surf, float(_settings.get("routed_lakes.area_km2_default"))), dtype=torch.float32))
print(f"[etl] lacs troncon.trl imposes : {int(_cv.sum())}/{int(_lake_b.sum())} | "
      f"k_lake med {float(_npl.nanmedian(_npl.where(_cv, _c/_npl.clip(_surf*1e6,1,None), _npl.nan))):.2e} /s")
if _settings.raw("evaporation.open_water", "0") == "1":
    # EVAPORATION DE L'EAU LIBRE PAR TEMPS SEC (2026-10-04, registre R285) : la colonne
    # n'evapore l'eau libre qu'a hauteur de la pluie du jour. Fraction d'eau libre de
    # l'occupation, moins la surface des lacs routes rapportee a l'aire locale.
    _lcw = getattr(model.vertical_column, "_land_cover", None) or {}
    if "f_water_raw" not in _lcw:
        raise RuntimeError("ETL_EVAP_EAU_LIBRE : occupation du sol absente (f_water_raw)")
    _Alw = td.territorial.get_physical("area_km2_local").float().cpu()
    _lak = getattr(model, "_lake_area_km2", None)
    _rw = torch.zeros_like(_Alw) if _lak is None else torch.where(td.graph.is_lake.bool().cpu(), _lak.float().cpu(), torch.zeros_like(_Alw))
    _fw = torch.clamp(_lcw["f_water_raw"].float().cpu() - _rw / _Alw.clamp(min=1e-6), 0.0, 1.0)
    model.set_open_water_evaporation(_fw.to(DEVICE))
    model._lakes_forcing_P_mean = FORCING[:, :, 0].float().mean(dim=0).to(DEVICE)  # precipitation moyenne (mm/j), lue par les lacs hors reseau
    # Part de l'eau libre hors lacs routes : lue par le reservoir de l'eau libre, ici ou au banc fictif.
    model._open_water_part = torch.where(_lcw["f_water_raw"].float().cpu() > 0, _fw / _lcw["f_water_raw"].float().cpu().clamp(min=1e-6), torch.zeros_like(_fw)).to(DEVICE)
    print(f"[etl] evaporation de l'eau libre par temps sec : fraction {float((_fw * _Alw).sum() / _Alw.sum()):.3f} du domaine")
    if _settings.get("lakes.enabled"):
        # LACS HORS RESEAU (section [lakes], 2026-11-04) : une part de la production locale traverse
        # un reservoir de la surface d'eau libre hors lacs routes, qui retient la fonte et la rend
        # l'ete (R267-R279, R491) ; le ruissellement des processus declares le contourne (R492).
        # Sejour deduit du volume des lacs (2026-11-05) : R = precipitation moyenne x coefficient d'ecoulement.
        if _settings.get("lakes.share_table"):
            # Part mesuree sur la topographie (lakes.share_table, 2026-11-25) : remplace 1 - exp(-c f).
            from meandre.model import lake_share_at
            _share_m = lake_share_at(td.node_coords, _settings.get("lakes.share_table"))
            model.set_lake_share(_share_m.to(DEVICE))
            print(f"[etl] lacs hors reseau : part mesuree sur la topographie, moyenne {float(_share_m.mean()):.3f} (formule 1 - exp(-c f) : {float((1.0 - torch.exp(-float(_settings.get('lakes.share_coefficient')) * _fw)).mean()):.3f})")
        model.set_distributed_lakes_from_settings(_fw.to(DEVICE), model._lakes_forcing_P_mean)
        _c_l = float(_settings.get("lakes.share_coefficient"))
        _learn_l = _settings.get("lakes.learn")
        if model._lakes_runoff is not None:
            with torch.no_grad():
                _Tn = model.distributed_lakes_values()["T"].cpu()
            _sel = _fw > 0.005
            print(f"[etl] lacs hors reseau : hauteur mobilisable {_settings.get('lakes.mobilizable_depth_mm'):g} mm, sejour deduit par troncon (eau libre > 0,5 %) mediane {float(_Tn[_sel].median()):.0f} j, 10e et 90e centiles {float(_Tn[_sel].quantile(0.1)):.0f} et {float(_Tn[_sel].quantile(0.9)):.0f} j")
        _rd_l = 1.0 - torch.exp(-_c_l * _fw)
        print(f"[etl] lacs hors reseau : part de la production qui les traverse {float((_rd_l * _Alw).sum() / _Alw.sum()):.2f}, " + (f"hauteur mobilisable {_settings.get('lakes.mobilizable_depth_mm'):g} mm" if model._lakes_runoff is not None else f"sejour {_settings.get('lakes.residence_days'):g} j") + f" a {_settings.get('lakes.reference_height_m'):g} m, exposant {_settings.get('lakes.outflow_exponent'):g}, appris : {', '.join(_learn_l) or 'aucun'}")
    if _settings.get("evaporation.open_water_reservoir"):
        # RESERVOIR DE L'EAU LIBRE (2026-11-03) : la pluie sur l'eau libre hors lacs routes passe par
        # un stock au lieu de rejoindre la riviere le jour meme ; part = eau libre hors lacs routes
        # sur eau libre totale. L'evaporation reste prise sur le debit lateral (R285).
        _T, _beta, _href = (float(x) for x in _settings.get("evaporation.open_water_reservoir").split(","))
        model.set_open_water_reservoir(model._open_water_part, _T, _beta, _href, evap_lateral=True)
        print(f"[etl] reservoir de l'eau libre : sejour {_T:g} j a {_href:g} m, exposant {_beta:g}")
if "ETL_WARM_FROM" in os.environ:
    model.load(os.environ["ETL_WARM_FROM"])
    print(f"[etl] départ à chaud depuis {os.path.basename(os.environ['ETL_WARM_FROM'])}")
    if model.keep_start_under_new_slopes():
        print(f"[etl] pente de river_bed_factor {_settings.get('field_constraints.river_bed_slope'):g} contre {_settings.get('field_constraints.river_bed_slope_from'):g} au point de reprise : sortie brute remise a l'echelle, facteur du lit de depart inchange")
if _settings.get("column.deep_retention_pedotransfer"):
    from meandre.data.pedotransfer import saxton_rawls

    _retention = {}
    for _layer in (2, 3):
        _sand, _clay = (r["domain"].texture_fractions or {}).get(
            _layer, (np.full(n_nodes, np.nan), np.full(n_nodes, np.nan)))
        _known = np.isfinite(_sand) & np.isfinite(_clay)
        _props = saxton_rawls(np.where(_known, _sand, 0.40), np.where(_known, _clay, 0.20))
        _retention[_layer] = {k: torch.as_tensor(_props[k], device=DEVICE)
                             for k in ("theta_fc", "theta_wp")}
        print(f"[etl] pédotransfert L{_layer} : {_known.sum()}/{n_nodes} textures, repli loam ailleurs")
    model.vertical_column.deep_retention = _retention
# COURBE DE VAN GENUCHTEN PARAMETREE DIRECTEMENT (column.vg_direct, 2026-11-30) : teneur residuelle par troncon, de la classe de
# texture USDA (couche 1, et couche 3 pour le sol profond) dans column.vg_texture_table ; alpha et n sont des sorties du champ,
# centrees sur la meme table par les priors (spatial.priors, priors.keys).
if _settings.get("column.vg_direct"):
    from meandre import priors as _priors_vg
    _vgt = _priors_vg.vg_table_per_reach(n_nodes, r["domain"].texture_fractions)
    model.vertical_column.set_vg_residual(_vgt["1"]["theta_r"], _vgt["deep"]["theta_r"])
    for _part, _v in _vgt.items():
        _cls, _cnt = np.unique(_v["class"], return_counts=True)
        print(f"[etl] van Genuchten direct, {'couche 1' if _part == '1' else 'sol profond'} : {int(_v['known'].sum())}/{n_nodes} textures, repli loam ailleurs ; classes " + ", ".join(f"{c} {k}" for c, k in sorted(zip(_cls, _cnt), key=lambda t: -t[1])))
# PRIORS PAR TRONCON (etape 3, 2026-10-26). Centres tires du domaine (texture par couche, epaisseur
# des depots) ; les valeurs du modele charge sont conservees exactement a l'adoption. Un point de
# reprise deja affine sous prior porte ses centres et decalages : on les relit, sans recalculer.
if _settings.get("spatial.priors"):
    from meandre import priors as _priors
    _dom = r["domain"]
    _k3_center = None
    if _settings.get("priors.k_sat_3_center") == "substratum":
        # Centre de K_sat_3 : conductivite du substratum par troncon (classe de drainage), en m/j.
        if globals().get("_substratum_k") is None:
            raise ValueError("priors.k_sat_3_center = substratum demande [soil.ceiling_from_drainage] et un processus de percolation a plafond")
        _k3_center = np.asarray(_substratum_k, dtype=float) * 24.0
        print(f"[etl] prior de K_sat_3 centre sur le substratum : mediane {np.median(_k3_center) * 1000:.2f} mm/j")
    _ksub_center = None
    if _settings.get("priors.k_sub_center") in ("drainage", "materials"):
        if globals().get("_substratum_k") is None:
            raise ValueError("priors.k_sub_center demande [soil.ceiling_from_drainage] ou [soil.ceiling_from_materials] et un processus de percolation")
        _ksub_center = np.asarray(_substratum_k, dtype=float)
        print(f"[etl] prior du plafond de percolation centre sur {'la regle de drainage' if _settings.get('priors.k_sub_center') == 'drainage' else 'le materiau sous le sol'} : mediane {np.median(_ksub_center) * 24000:.2f} mm/j")
    _pri = _priors.soil_priors(n_nodes, _dom.texture_fractions, _dom.deposit_thickness_m, k_sat_3_center_m_per_day=_k3_center, k_sub_center_m_per_h=_ksub_center)
    _start_at_center = tuple(k for k in (_settings.get("priors.start_at_center") or "").replace(" ", "").split(",") if k)
    _sd_keys = set(torch.load(os.environ["ETL_WARM_FROM"], map_location="cpu")["state_dict"]) if "ETL_WARM_FROM" in os.environ else set()
    _gate = any(k.startswith("spatial_encoder._pr_o_") for k in _sd_keys)
    if _gate:
        # Les sorties dont le point de reprise porte deja le prior sont relues ; une sortie nouvellement
        # placee sous prior (le plafond, 2026-11-16) est adoptee ensuite, comme sur un modele sans prior.
        _old = {k: v for k, v in _pri.items() if f"spatial_encoder._pr_o_{k}" in _sd_keys}
        _new = {k: v for k, v in _pri.items() if k not in _old}
        for _k, (_c, _s) in _old.items():
            model.spatial_encoder.set_prior(_k, _c, _s)
        model.load(os.environ["ETL_WARM_FROM"])
        print(f"[etl] priors par troncon relus du point de reprise ({len(_old)} sorties)")
        # Le second chargement efface la remise a l'echelle faite apres le premier (R718).
        if model.keep_start_under_new_slopes():
            print("[etl] pente de river_bed_factor : sortie brute remise a l'echelle apres la relecture des priors")
        if _new:
            _rap = model.spatial_encoder.adopt_priors(td.node_coords, r["territorial"].data, _new, preserve=True, start_at_center=_start_at_center)
            print(f"[etl] priors adoptes en plus : {', '.join(_new)}" + (f" ; depart au centre pour {', '.join(k for k in _new if k in _start_at_center)}" if _start_at_center else ""))
    else:
        _rap = model.spatial_encoder.adopt_priors(td.node_coords, r["territorial"].data, _pri, preserve="ETL_WARM_FROM" in os.environ, start_at_center=_start_at_center)
        if _start_at_center:
            print(f"[etl] priors : depart au centre pour {', '.join(_start_at_center)}")
        print(f"[etl] priors par troncon adoptes ({len(_pri)} sorties) ; " + _priors.summary(_pri))
        for _k, (_m, _q) in sorted(_rap.items()):
            print(f"       {_k:16s} deviation standardisee au depart : mediane {_m:.2f}, 90e centile {_q:.2f}")
if _settings.get("column.vg_direct"):
    with torch.no_grad():
        _sp_vg = model.spatial_encoder(td.node_coords, td.territorial.to_tensor())
    for _k in ("vg_alpha_1", "vg_n_1", "vg_alpha_deep", "vg_n_deep"):
        _v = getattr(_sp_vg, _k).detach().cpu().numpy()
        print(f"[etl] depart {_k:13s} : 10e centile {np.quantile(_v, 0.1):.3g}, mediane {np.median(_v):.3g}, 90e centile {np.quantile(_v, 0.9):.3g}, min {_v.min():.3g}, max {_v.max():.3g}")
# BANC JUMEAU, VERITE CONNUE (2026-11-16) : `bench.twin_truth = "graine,echelle"` pose sur les lignes de
# sortie du champ nommees par `bench.twin_outputs` un motif spatial tire au hasard mais exprimable par
# le champ : poids aleatoires sur les traits du tronc, renormalises pour que la sortie brute ait un
# ecart-type `echelle` (en decades pour une sortie en log10) et une moyenne tiree dans [-echelle, echelle].
# Simuler avec cette verite donne les debits que l'apprentissage devra retrouver.
if _settings.get("bench.twin_truth"):
    _seed, _scale = (float(x) for x in _settings.get("bench.twin_truth").split(","))
    _names_tw = [f.name for f in __import__("dataclasses").fields(type(model.spatial_encoder(td.node_coords, td.territorial.to_tensor())))]
    _gen = torch.Generator().manual_seed(int(_seed))
    with torch.no_grad():
        _h = model.spatial_encoder._trunk(td.node_coords, td.territorial.to_tensor())
        for _o in _settings.get("bench.twin_outputs").split(","):
            _j = _names_tw.index(_o)
            _w = torch.randn(_h.shape[1], generator=_gen).to(_h)
            _raw = _h @ _w
            _w = _w * (_scale / float(_raw.std().clamp(min=1e-9)))
            _b = _scale * float(2.0 * torch.rand(1, generator=_gen) - 1.0) - float((_h @ _w).mean())
            model.spatial_encoder.fc_out.weight[_j] = _w
            model.spatial_encoder.fc_out.bias[_j] = _b
            print(f"[banc jumeau] verite posee sur {_o} : graine {int(_seed)}, ecart-type de la sortie brute {_scale:g}")
# SORTIES DU CHAMP IMPOSEES PAR TRONCON (spatial.imposed_fields, 2026-11-23) : la table remplace la sortie du champ la ou elle porte une valeur.
if _settings.get("spatial.imposed_fields"):
    from meandre.run.imposed_fields import read_imposed_fields
    _imp_path = _settings.get("spatial.imposed_fields").replace("{DERIVES}", _paths.DERIVED_ROOT)
    _imp = read_imposed_fields(_imp_path, _territories())
    model.spatial_encoder.imposed_values = {_k: (torch.as_tensor(np.nan_to_num(_v), dtype=torch.float32, device=DEVICE), torch.as_tensor(np.isfinite(_v), device=DEVICE)) for _k, _v in _imp.items()}
    print("[etl] champ spatial : valeurs imposees par troncon depuis " + _imp_path + " | " + ", ".join(f"{_k} sur {int(np.isfinite(_v).sum())}/{len(_v)} troncons, mediane {float(np.nanmedian(_v)):.3g}" for _k, _v in _imp.items()))
if os.environ.get("ETL_MULT_FIXE"):
    # Multiplicateurs FIXES sur des sorties du champ (2026-10-04), meme syntaxe que le banc
    # ("K_c:1.3,C_f:0.9") : passe avant de sensibilite sur un modele entraine.
    model.spatial_encoder.multipliers = {a.split(":")[0]: torch.tensor(float(a.split(":")[1]), device=DEVICE) for a in os.environ["ETL_MULT_FIXE"].split(",")}
    print(f"[etl] champ spatial : multiplicateurs fixes {os.environ['ETL_MULT_FIXE']}")
if os.environ.get("ETL_MULT_COPIES"):
    # Un jeu de facteurs par copie du sous-bassin (2026-12-03) : plusieurs centaines de tests dans une seule passe.
    from meandre.run.parameter_copies import node_multipliers, read_copies
    _cp_fields, _cp_factors = read_copies(os.environ["ETL_MULT_COPIES"])
    _cp = node_multipliers(_cp_fields, _cp_factors, [int(_n) for _, _, _, _n in _territories()], device=DEVICE)
    # La profondeur du lit n'est pas une sortie du champ : son facteur va a la colonne.
    if "river_bed_depth" in _cp:
        model.vertical_column.river_bed_factor = _cp.pop("river_bed_depth")
    model.spatial_encoder.multipliers = {**(getattr(model.spatial_encoder, "multipliers", None) or {}), **_cp}
    print(f"[etl] copies : {len(_cp_factors)} jeux de facteurs sur {_cp_fields}")
if os.environ.get("MEANDRE_DUMP_CHAMPS"):
    # CHAMPS SEULS (2026-10-27) : les sorties du champ spatial par troncon, modele charge (priors et
    # prolongements compris), sans simuler ; quelques minutes, sur processeur au besoin.
    import dataclasses as _dataclasses
    with torch.no_grad():
        _fields_out = model.spatial_encoder(td.node_coords, r["territorial"].data if hasattr(r["territorial"], "data") else td.territorial.to_tensor())
    _field_arrays = {f.name: getattr(_fields_out, f.name).detach().cpu().numpy() for f in _dataclasses.fields(type(_fields_out)) if torch.is_tensor(getattr(_fields_out, f.name))}
    if getattr(_fields_out, "Z1", None) is not None:
        _field_arrays["Z1"] = _fields_out.Z1.detach().cpu().numpy()
    np.savez_compressed(os.environ["MEANDRE_DUMP_CHAMPS"], node_ids=np.asarray(r.get("node_ids", np.arange(len(td.node_coords)))), **_field_arrays)
    print(f"[etl] champs ecrits : {os.environ['MEANDRE_DUMP_CHAMPS']} ({len(_field_arrays)} sorties)")
    sys.stdout.flush()
    os._exit(0)
print(f"[etl] modèle {sum(p.numel() for p in model.parameters()):,} params | ETP = Penman-Monteith")

_lake_lr = float(tcfg.get("lake_lr_mult", 50.0))
# ── VALIDATION CROISÉE SPATIALE (ETL_FOLD="k/K") ────────────────────────────
# Retire les jauges du pli k de l'ENTRAÎNEMENT (leur q_obs passe à NaN, donc elles ne
# pèsent ni dans la perte ni dans la validation) et rapporte le tenu de côté SUR ELLES.
# Mesure ce que le champ spatial produit là où il n'a JAMAIS vu de débit — question
# devenue centrale le 2026-08-11, la physique ancrée battant la physique apprise de
# 0.134 sur les bassins jaugés. Découpage déterministe (indices modulo K).
_FOLD = os.environ.get("ETL_FOLD")
_fold_test = None
# Liste explicite des stations retirees (trainer.held_out_stations, 2026-11-25) : un fichier, un identifiant par ligne, ou des
# identifiants separes par des virgules. Sert a retirer exactement les stations d'un autre modele, par exemple les plis du GRU temoin.
_held_spec = _settings.get("trainer.held_out_stations")
if _held_spec:
    from meandre.run.held_out import held_out_indices
    _held_idx = held_out_indices(_held_spec, r.get("station_ids", []))
    _FOLD = f"liste de {len(_held_idx)} stations"
if _FOLD:
    _ns = int(td.q_obs.shape[1])
    if _held_spec:
        _fold_test = _held_idx
    else:
        _k, _K = (int(x) for x in _FOLD.split("/"))
        _fold_test = [i for i in range(_ns) if i % _K == _k]
    _qo_full = td.q_obs.clone()   # COPIE INTACTE pour l'évaluation : masquer q_obs
    # retire les jauges de l'entraînement ET les rend inévaluables si on ne garde pas
    # l'original (erreur commise au premier essai : le pli ne rapportait rien).
    _qo = td.q_obs.clone()
    _qo[:, _fold_test] = float("nan")
    td = _dc_replace(td, q_obs=_qo)
    r["train_data"] = td
    # La validation choisit le point de reprise : les stations retirees en sortent aussi, sinon la selection les verrait (2026-11-25).
    _qv = vd.q_obs.clone()
    _qv[:, _fold_test] = float("nan")
    vd = _dc_replace(vd, q_obs=_qv)
    r["val_data"] = vd
    print(f"[etl] PLI SPATIAL {_FOLD} : {len(_fold_test)}/{_ns} jauges RETIRÉES de "
          f"l'entraînement et de la validation (indices {_fold_test})")

# BANC JUMEAU, OBSERVATIONS FABRIQUEES (2026-11-16) : `observations.synthetic_q` nomme un fichier ecrit
# par --dump-q sur toute la periode ; ses debits simules remplacent les observes, aux seuls jours
# observes (memes lacunes que les vraies series), entrainement et validation.
if _settings.get("observations.synthetic_q"):
    import pandas as pd
    _zs = np.load(_settings.get("observations.synthetic_q"), allow_pickle=True)
    if list(_zs["station_ids"]) != list(r.get("station_ids", [])):
        raise ValueError("observations.synthetic_q : stations differentes de celles du domaine")
    _syn = pd.Series(range(len(_zs["dates"])), index=pd.to_datetime(_zs["dates"]))
    _times = pd.DatetimeIndex(r["times"])
    for _name, _d, _start in (("train_data", td, td.train_slice.start), ("val_data", vd, vd.val_slice.start)):
        _dates = _times[_start:_start + _d.q_obs.shape[0]]
        _rows = _syn.reindex(_dates).to_numpy()
        if np.isnan(_rows.astype(float)).any():
            raise ValueError(f"observations.synthetic_q : le fichier ne couvre pas la periode de {_name}")
        _q = torch.as_tensor(_zs["q_sim"][_rows.astype(int)], dtype=_d.q_obs.dtype, device=_d.q_obs.device)
        _q = torch.where(torch.isfinite(_d.q_obs), _q, torch.full_like(_q, float("nan")))
        r[_name] = _dc_replace(_d, q_obs=_q)
    td, vd = r["train_data"], r["val_data"]
    print(f"[banc jumeau] debits observes remplaces par {os.path.basename(_settings.get('observations.synthetic_q'))}, memes lacunes")
# BANC JUMEAU, APPRENTISSAGE RESTREINT (2026-11-16) : `trainer.learn_only_outputs` nomme les sorties du
# champ apprises ; tout le reste du modele est fige, et les gradients des autres lignes de sortie sont annules.
if _settings.get("trainer.learn_only_outputs"):
    _keep_tw = _settings.get("trainer.learn_only_outputs").split(",")
    _names_tw = [f.name for f in __import__("dataclasses").fields(type(model.spatial_encoder(td.node_coords, td.territorial.to_tensor())))]
    _rows_tw = torch.zeros(model.spatial_encoder.fc_out.weight.shape[0], dtype=torch.bool)
    for _o in _keep_tw:
        _rows_tw[_names_tw.index(_o)] = True
    _rows_tw = _rows_tw.to(model.spatial_encoder.fc_out.weight.device)
    for _n, _p in model.named_parameters():
        _p.requires_grad_(_n in ("spatial_encoder.fc_out.weight", "spatial_encoder.fc_out.bias"))
    model.spatial_encoder.fc_out.weight.register_hook(lambda g: g * _rows_tw[:, None].to(g.dtype))
    model.spatial_encoder.fc_out.bias.register_hook(lambda g: g * _rows_tw.to(g.dtype))
    print(f"[banc jumeau] apprentissage restreint aux sorties {', '.join(_keep_tw)}")

# APPRENTISSAGE RESTREINT PAR NOM (2026-11-24) : `trainer.learn_only_parameters` ne laisse libres que les paramètres
# dont le nom contient l'un des motifs, pour juger une pièce apprise sans que l'affinage déplace le reste du modèle.
if _settings.get("trainer.learn_only_parameters"):
    from meandre.training.trainer import restrict_trainable
    _free_lp = restrict_trainable(model, _settings.get("trainer.learn_only_parameters").split(","))
    print(f"[apprentissage restreint] {len(_free_lp)} paramètres libres : {', '.join(_free_lp)[:300]}")

tconf = TrainingConfig(
    lake_lr_mult=_lake_lr,
    n_epochs=N_EPOCHS,
    lr=float(os.environ.get("ETL_LR", tcfg.get("lr", 5e-4))),
    # ETL_CHUNK : taille du bloc d'accumulation, en jours. Reglage absent jusqu'au
    # 2026-09-21, alors qu'il commande la memoire de la carte. La recette provinciale,
    # toutes contraintes actives, retient six diagnostics rattaches au graphe et depasse
    # huit gigaoctets a 45 jours ; sur une carte de grappe elle passe, sur une carte
    # portable il faut pouvoir descendre.
    chunk_steps=int(os.environ.get("ETL_CHUNK", tcfg.get("chunk_steps", 45))),
    tbptt_steps=int(tcfg.get("tbptt_steps", 365)),
    # la cle TOML s'appelle `grad_clip` ; `clip_grad_norm` (lu jusqu'au 2026-08-22)
    # n'existe dans aucune config -- benin car la valeur egale le defaut (1.0),
    # mais c'est le meme motif que la dette #16, attrape par le test de famille.
    grad_clip=float(tcfg.get("grad_clip", 1.0)),
    # GRACE EN FORME PLUTOT QU'EN NIVEAU. Le mode forme existe depuis le 2026-08-26 et
    # n'avait jamais ete branche : aucune configuration ni aucun pilote ne le posait. Le
    # terme en niveau, compare en millimetres a sigma = 25 mm, valait 37 a 395 sur huit
    # epoques en Outaouais, soit six a vingt ecarts-types, contre 0,41 a 0,53 pour
    # l'ensemble des termes de debit. C'est la situation que le code annonce lui-meme comme
    # insatisfaisable, et qui avait fait tomber le modele de 0,52 a 0,34 a la mesure du
    # 2026-08-26.
    tws_shape_only=os.environ.get("ETL_TWS_FORME", str(int(tcfg.get("tws_shape_only", 0)))) == "1",
    w_prior=float(tcfg.get("w_prior", 0.005)),
    w_deviation_prior=float(os.environ.get("ETL_W_DEVIATION_PRIOR", tcfg.get("w_deviation_prior", 0.0))),
    w_latent_reg=float(tcfg.get("w_latent_reg", 1e-3)),
    # Choix du point de reprise (2026-10-01) : par la perte de debit sur la validation des que
    # l'etiage est dans la perte ; avec le KGE seul, l'etiage ne comptait pas dans le modele
    # retenu. [training] best_metric le fixe, ETL_CHOIX le surcharge.
    best_metric=os.environ.get("ETL_CHOIX") or tcfg.get("best_metric") or ("val_loss" if (lcfg.get("w_low_flow", 0.0) > 0 or lcfg.get("w_fdc_low", 0.0) > 0) else "kge_median"),
    # autopilot du TOML : LR plateau + garde-fou régression (sans lui, GASP/MONT-etl
    # divergeaient après le pic epoch ~7-12, val -0.15 non rattrapée — bug 2026-07-22)
    # Montee du taux : cinq epoques par defaut, ce qui vide un entrainement de huit epoques ;
    # ETL_WARMUP la regle (2026-10-01).
    warmup_epochs=int(os.environ.get("ETL_WARMUP", tcfg.get("warmup_epochs", 5))),
    autopilot=bool(tcfg.get("autopilot", True)),
    autopilot_grace_epochs=int(tcfg.get("autopilot_grace_epochs", 8)),
    autopilot_lr_patience=int(tcfg.get("autopilot_lr_patience", 6)),
    autopilot_lr_factor=float(tcfg.get("autopilot_lr_factor", 0.5)),
    autopilot_lr_min=float(tcfg.get("autopilot_lr_min", 1e-5)),
    autopilot_beta_threshold=float(tcfg.get("autopilot_beta_threshold", 0.10)),
    autopilot_restart_regression=float(tcfg.get("autopilot_restart_regression", 0.05)),
    autopilot_restart_max=int(tcfg.get("autopilot_restart_max", 3)),
    # Dette #16 (2026-08-22) : cette cle MANQUAIT dans l'enumeration, donc patience
    # restait au defaut 0 et l'arret anticipe ne s'est JAMAIS declenche dans le pilote
    # quebecois -- les 53 configs portant `patience = 8` n'y changeaient rien, et le run
    # aux-A a fait 10 epoques d'effondrement complet sans s'arreter. Troisieme instance
    # du motif « construction par enumeration » (dettes #14, #15).
    patience=int(tcfg.get("patience", 0)),
    val_every=1,
    # Constantes de la boucle d'entrainement, declarees dans [training] (2026-11-05) ; defauts = valeurs jusque-la en dur.
    weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    eta_min_factor=float(tcfg.get("eta_min_factor", 0.01)),
    spinup_steps=int(tcfg.get("spinup_steps", 730)),
    warm_spinup_steps=int(tcfg.get("warm_spinup_steps", 90)),
    best_metric_tolerance=float(tcfg.get("best_metric_tolerance", 0.005)),
    autopilot_gamma_threshold=float(tcfg.get("autopilot_gamma_threshold", 0.20)),
    autopilot_restart_min_no_improve=int(tcfg.get("autopilot_restart_min_no_improve", 3)),
    autopilot_restart_lr_factor=float(tcfg.get("autopilot_restart_lr_factor", 0.5)),
    burn_in_days=int(tcfg.get("burn_in_days", 60)),
    burn_in_first_days=int(tcfg.get("burn_in_first_days", 90)),
    chunk_merge_days=int(tcfg.get("chunk_merge_days", 60)),
    random_chunk_offset=bool(tcfg.get("random_chunk_offset", True)),
    chunk_anchor_doy=int(tcfg.get("chunk_anchor_doy", 0)),
    chunk_anchor_jitter_days=int(tcfg.get("chunk_anchor_jitter_days", 60)),
    rollback_spike_factor=float(tcfg.get("rollback_spike_factor", 3.0)),
    rollback_ema_weight=float(tcfg.get("rollback_ema_weight", 0.2)),
    rollback_max=int(tcfg.get("rollback_max", 3)),
    rollback_lr_factor=float(tcfg.get("rollback_lr_factor", 0.5)),
    aux_ema_weight=float(tcfg.get("aux_ema_weight", 0.02)),
)
# CE QUI CONTRAINT REELLEMENT LE MODELE, lu dans l'objet de perte et dans les donnees,
# jamais dans la config (dette #15 : une ligne codee en dur a fait croire pendant des
# semaines que la demande ET apprise etait active alors que la colonne l'ignorait ;
# dette #14 : `w_snow = 0.3` etait annonce alors que la cible avait ete perdue en route).
# On imprime le poids ET la presence de la cible, cote a cote.
_lf = r["loss_fn"]
# PAIRES DE STATIONS EMBOITEES (2026-11-02, R467) : une station amont dans le bassin d'une station
# aval, d'aire inferieure a 80 % de celle de l'aval ; aires drainees du modele.
if getattr(_lf, "w_nested", 0.0) > 0:
    _src, _dst = td.graph.edge_index[0].cpu().numpy(), td.graph.edge_index[1].cpu().numpy()
    _parents = {}
    for _a, _b in zip(_src, _dst):
        _parents.setdefault(int(_b), []).append(int(_a))
    _area_local = td.territorial.get_physical("area_km2_local").float().cpu().numpy()
    _sidx = [int(i) for i in torch.as_tensor(td.station_idx).cpu().tolist()]
    _basins = []
    for _n0 in _sidx:
        _seen, _stack = {_n0}, [_n0]
        while _stack:
            for _p in _parents.get(_stack.pop(), []):
                if _p not in _seen:
                    _seen.add(_p)
                    _stack.append(_p)
        _basins.append(_seen)
    _basin_area = [float(_area_local[list(b)].sum()) for b in _basins]
    _pairs = [(i, j) for i in range(len(_sidx)) for j in range(len(_sidx)) if i != j and _sidx[i] in _basins[j] and _basin_area[i] < 0.8 * _basin_area[j]]
    _lf.nested_pairs = torch.as_tensor(_pairs, dtype=torch.long, device=DEVICE).reshape(-1, 2)
    _lf.nested_areas = torch.as_tensor([(_basin_area[i], _basin_area[j]) for i, j in _pairs], dtype=torch.float32, device=DEVICE).reshape(-1, 2)
    print(f"[etl] attenuation entre stations emboitees : {len(_pairs)} paires, poids {_lf.w_nested:g}")
print("[etl] contraintes auxiliaires effectives :")
for _name, _weights, _target in (
        ("MODIS ET (MOD16)", getattr(_lf, "w_et", 0.0), td.et_obs),
        ("  mode ET", getattr(_lf, "et_mode", "?"), None),
        ("MODIS couverture nivale", getattr(_lf, "w_snow", 0.0), td.swe_obs),
        ("CanSWE masse du manteau", getattr(_lf, "w_swe_mass", 0.0), td.swe_mass_obs),
        ("GRACE TWS mensuel", getattr(_lf, "w_tws", 0.0), td.tws_obs),
        ("GRACE biais saisonnier", getattr(_lf, "w_tws_clim", 0.0), td.tws_obs)):
    if _name == "  mode ET":
        print(f"        {_name:<26s} {_weights}")
        continue
    _state = ("ACTIVE" if (_weights > 0 and _target is not None)
             else "eteinte" if _weights == 0 else "POIDS SANS CIBLE")
    print(f"        {_name:<26s} poids {_weights:<6g} cible "
          f"{'presente' if _target is not None else 'ABSENTE':<9s} -> {_state}")

if _settings.get("quantile.enabled"):
    # GEL DU SOCLE : tout sauf la tete quantile. La mediane reste exactement le Q_sim
    # du point de reprise charge par ETL_WARM_FROM ; seule l'enveloppe s'apprend.
    _free = 0
    for _name, _p in model.named_parameters():
        if "quantile_head" in _name:
            _p.requires_grad = True; _free += _p.numel()
        else:
            _p.requires_grad = False
    r["loss_fn"].w_quantile = 1.0
    # le debit ne doit plus tirer le socle : tous les poids de debit a zero
    for _k in ("w_nse", "w_kge", "w_mse", "w_log_mse", "w_pbias", "w_peak",
               "w_et", "w_tws", "w_tws_clim", "w_snow"):
        if hasattr(r["loss_fn"], _k):
            setattr(r["loss_fn"], _k, 0.0)
    tconf.best_metric = "nll"
    tconf.w_prior = 0.0
    # PROGRAMME DU TAUX D'APPRENTISSAGE PROPRE A CETTE PHASE (2026-09-11). Le socle
    # monte en cinq epoques puis descend en cosinus jusqu'a 1 % du taux initial : c'est un
    # reglage d'AFFINAGE d'un champ physique deja entraine. La tete de quantiles, elle,
    # part de zero et n'a que 1772 poids. Mesure sur la Cote-Nord B, huit epoques : la
    # couverture de l'intervalle a 90 % montait encore, de 0,419 a 0,539, quand le taux
    # s'est effondre de 1e-2 a 1e-4 et a fige l'apprentissage. Le commentaire de
    # `TrainerConfig.eta_min_factor` decrit exactement ce piege. On tient donc le taux
    # CONSTANT et on supprime la montee : la tete apprend du premier pas au dernier.
    tconf.eta_min_factor = 1.0
    tconf.warmup_epochs = 0
    print("[etl] phase quantile : taux d'apprentissage constant, sans montee progressive")
    print(f"[etl] PHASE QUANTILE : socle gele, {_free:,} parametres libres "
          f"(tete K=6), best_metric nll, pertes de debit a zero")

# DIAGNOSTICS A RETENIR POUR LE GRADIENT. Un diagnostic rattache au graphe coute la memoire
# que MEANDRE_DIAG_CPU economise. On ne retient donc que ceux dont un terme ACTIF derive, et
# on le calcule depuis les poids reellement poses, pour qu'activer un terme suffise.
# Les poids se lisent sur l'OBJET DE PERTE et non dans la configuration : certains y sont
# poses apres coup. Lus dans la configuration, ils pouvaient valoir zero et le diagnostic dont
# un terme derive n'etait pas retenu (2026-09-22).
def _weights(field_name):
    # L'objet de perte prime DES LORS qu'il porte l'attribut, y compris a zero : le pilote
    # peut eteindre un terme que la configuration allumait, et un repli sur la configuration
    # le rallumerait en douce.
    v = getattr(r["loss_fn"], field_name, None)
    return float(v if v is not None else lcfg.get(field_name, 0.0) or 0.0)


_needs = {"etr": _weights("w_et"),
            "swe": _weights("w_snow") or _weights("w_swe_mass"),
            "s_gw": _weights("w_tws"),
            "theta1": _weights("w_tws"), "theta2": _weights("w_tws"),
            "theta3": _weights("w_tws")}
_guard = sorted(k for k, v in _needs.items() if float(v or 0.0) > 0.0)
_settings.override("diagnostics.retained", ",".join(_guard), force=True)
print(f"[etl] diagnostics retenus pour le gradient : {_guard or 'aucun'}")

# BANC DE SENSIBILITE. Le pilote appelle le banc plutot que l'inverse : il lit
# soixante-dix-neuf variables d'environnement et c'est lui qui definit le modele, si bien
# qu'en reconstruire un a cote mesurerait autre chose. Il se termine par ailleurs sur un arret
# brutal du processus et ne peut donc pas rendre la main.
if os.environ.get("MEANDRE_SONDE_CONFLIT") == "1":
    # CONFLIT CRUE CONTRE ETIAGE (2026-10-27) : derivee des erreurs de crue et d'etiage par champ.
    from importlib.machinery import SourceFileLoader as _SFL2
    # La sonde appartient a son experience (experiments/layer3-drainage), pas au pilote.
    _probe = _SFL2("conflict_probe", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments", "layer3-drainage", "conflict_probe.py")).load_module()
    # Groupes de stations facultatifs : un fichier station_id,regime (MEANDRE_SONDE_CONFLIT_GROUPES).
    _groups = None
    if os.environ.get("MEANDRE_SONDE_CONFLIT_GROUPES"):
        import pandas as _pd_g
        _regimes = _pd_g.read_csv(os.environ["MEANDRE_SONDE_CONFLIT_GROUPES"], dtype={"station_id": str})
        _groups = dict(zip(_regimes["station_id"], _regimes["regime"]))
    # Longueur des blocs entre lesquels l'etat est detache (MEANDRE_SONDE_CONFLIT_BLOC, 30 jours par defaut).
    _probe.measure(model, td, DEVICE, block=int(os.environ.get("MEANDRE_SONDE_CONFLIT_BLOC", "30")), output=os.environ.get("MEANDRE_SONDE_CONFLIT_SORTIE"), station_ids=r.get("station_ids"), groups=_groups)
    sys.stdout.flush()
    os._exit(0)

if os.environ.get("MEANDRE_SENSIBILITE") == "1":
    from importlib.machinery import SourceFileLoader as _SFL

    _bench = _SFL("sensibilite", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probes", "sensitivity.py")).load_module()
    _bench.measure(model, td, r["times"], DEVICE,
                  day_count=int(os.environ.get("MEANDRE_SENSIBILITE_JOURS", "365")),
                  step_output=os.environ.get("MEANDRE_SENSIBILITE_SORTIE"))
    sys.stdout.flush()
    os._exit(0)

if os.environ.get("MEANDRE_SONDE_DOMAINE"):
    # SONDE DU DOMAINE (2026-10-13) : tout ce qui est pose par troncon dans le modele et les
    # donnees, juste avant l'entrainement. Un territoire seul et le meme territoire dans un
    # domaine doivent donner les memes valeurs a son decalage pres.
    def _np(x):
        x = getattr(x, "_host", x)
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=float)
    _sd = {"node_coords": _np(td.node_coords), "q_obs": _np(td.q_obs), "station_idx": _np(td.station_idx),
           "station_var": _np(r["loss_fn"].station_var), "is_lake": _np(td.graph.is_lake)}
    for _k, _v in (getattr(model.vertical_column, "_land_cover", None) or {}).items():
        _sd[f"lc_{_k}"] = _np(_v)
    for _i, _pr in enumerate(getattr(getattr(model.vertical_column, "soil_profile", None), "processes", ()) or ()):
        if torch.is_tensor(_pr.ceiling):
            _sd[f"plafond_{_i}"] = _np(_pr.ceiling)
    for _k in ("_hgm_kernel", "_lake_area_km2", "_open_water_f"):
        if getattr(model, _k, None) is not None:
            _sd[_k.strip("_")] = _np(getattr(model, _k))
    for _k in td.territorial.physical:
        _sd[f"phys_{_k}"] = _np(td.territorial.physical[_k])
    if td.et_obs is not None:
        _sd["et_obs"] = _np(td.et_obs)
    if td.et_weight is not None:
        _sd["et_weight"] = _np(td.et_weight)
    with torch.no_grad():
        _sp0 = model.spatial_encoder(td.node_coords, td.territorial.to_tensor())
        _kl, _bl = model.spatial_encoder.lake_params(td.node_coords, td.territorial.to_tensor())
    _sd["k_lake"], _sd["beta_lake"] = _np(_kl), _np(_bl)
    _sd["k_gw"] = _np(_sp0.k_gw)
    _sd["territoires"] = np.array([f"{n}:{o}:{t}" for n, _i2, o, t in _territories()])
    np.savez(os.environ["MEANDRE_SONDE_DOMAINE"], **_sd)
    print(f"[sonde-domaine] {len(_sd)} grandeurs ecrites dans {os.environ['MEANDRE_SONDE_DOMAINE']}")
    sys.stdout.flush()
    os._exit(0)

# CHAMP EXPORTE OU IMPOSE (diagnostic de capacite, 2026-10-14, R374). MEANDRE_CHAMP_EXPORT=<f.npz>
# ecrit la sortie brute du champ (avant contraintes), ses entrees et les identifiants des troncons
# par territoire, puis s'arrete ; MEANDRE_CHAMP_IMPOSE=<f.npy> remplace la sortie brute du champ
# par ce tableau (troncons x sorties) pour toute la simulation.
if os.environ.get("MEANDRE_CHAMP_EXPORT"):
    with torch.no_grad():
        model.spatial_encoder(td.node_coords, td.territorial.to_tensor())
    _ex = {"brut": model.spatial_encoder.last_raw.float().cpu().numpy(),
           "coords": td.node_coords.float().cpu().numpy(),
           "territorial": td.territorial.to_tensor().float().cpu().numpy(),
           "territoires": np.array([f"{n}:{o}:{t}" for n, _i2, o, t in _territories()])}
    for _n, _ids, _o, _t in _territories():
        _ex[f"ids_{_n}"] = np.asarray(_ids)
    np.savez(os.environ["MEANDRE_CHAMP_EXPORT"], **_ex)
    print(f"[champ] sortie brute {_ex['brut'].shape} ecrite dans {os.environ['MEANDRE_CHAMP_EXPORT']}")
    sys.stdout.flush()
    os._exit(0)
if os.environ.get("MEANDRE_SONDE_CONFLIT"):
    model.spatial_encoder.capture_raw = True
if os.environ.get("MEANDRE_CHAMP_IMPOSE"):
    model.spatial_encoder.raw_imposed = torch.from_numpy(np.load(os.environ["MEANDRE_CHAMP_IMPOSE"])).to(DEVICE)
    print(f"[champ] sortie brute IMPOSEE depuis {os.environ['MEANDRE_CHAMP_IMPOSE']} {tuple(model.spatial_encoder.raw_imposed.shape)}")

tr = Trainer(model=model, loss_fn=r["loss_fn"], train_data=td, val_data=vd,
             config=tconf, run_name=f"{REG}-etl", checkpoint_path=CKPT)
# SONDE DU GRADIENT PAR BLOCS CONTRE LA SERIE (probe.block_vs_series_gradient, 2026-11-30) : a poids figes, derivee de la perte par
# rapport a chaque sortie du champ, somme des blocs comme l'entraineur la voit et serie entiere ; puis arret, sans entrainement.
if _settings.get("probe.block_vs_series_gradient"):
    from meandre.probes.block_vs_series import run_probe
    run_probe(tr, _settings.get("probe.block_vs_series_gradient"))
    sys.stdout.flush()
    raise SystemExit(0)
tr.fit()

# ── held-out 2022-2024 (best checkpoint) ─────────────────────────────────────
# ETL_EPOCHS=0 ne sauvegarde aucun point de reprise : on évalue alors le modèle EN
# MÉMOIRE. C'est le contrôle le moins cher qui soit — il mesure ce que vaut une
# initialisation AVANT le moindre pas de gradient, et il aurait évité plusieurs
# entraînements de 4 h lancés sur une initialisation jamais vérifiée.
if os.path.exists(CKPT):
    model.load(CKPT)
    # Le point de reprise RESTAURE krec_raw : sans ce rappel, ETL_KREC n'a aucun effet
    # en évaluation pure et un balayage de recharge mesure onze fois la même chose
    # (mesuré le 2026-08-19). Quand la recharge est GELÉE, elle vaut la valeur choisie
    # de bout en bout, y compris après le chargement.
    if _settings.raw("groundwater.krec_frozen", "0") == "1" and _settings.raw("groundwater.krec") is not None:
        _kv2 = float(_settings.raw("groundwater.krec"))
        model.spatial_encoder.set_uniform_krec(_kv2)
        print(f"[etl] krec ré-imposé après chargement : {_kv2:.1e} (gelé, uniforme)")
else:
    print(f"[etl] pas de point de reprise ({N_EPOCHS} époque(s)) : évaluation du modèle EN MÉMOIRE")
model.eval()
# ETL_CMP_NEIGE=1 demande aussi les diagnostics pour comparer le manteau simule aux
# releves CanSWE. La comparaison vit ICI, dans le pilote, et non dans un script annexe :
# les diagnostics qui vivaient a cote ont fini par mesurer un autre modele que le
# champion (fevrier annonce a 0.688 alors qu'il vaut 0.896).
_WANTS_DIAGNOSTICS = os.environ.get("ETL_CMP_NEIGE", "0") == "1"
# Le cache de carte a besoin des memes diagnostics pour la recharge et l'ETR
# (2026-09-06 : la premiere serie de caches est sortie sans eux, faute de cette ligne).
# ETL_DUMP_REACH_DIAG=0 les retire : sur le Quebec entier et 25 ans, les diagnostics
# journaliers de 27 834 troncons depassent 29 Go de memoire vive (2026-10-19). Le cache
# garde alors debits, parametres et prelevements, sans les flux verticaux.
_WANTS_DIAGNOSTICS = _WANTS_DIAGNOSTICS or (bool(os.environ.get("ETL_DUMP_REACH"))
                              and os.environ.get("ETL_DUMP_REACH_DIAG", "1") == "1")
# ETL_DUMP_STATIONS demande les diagnostics pour lui aussi (2026-10-23) : le chemin rapide
# ne se lit pas dans le debit, il se lit dans la part de surface et la part laterale.
_WANTS_DIAGNOSTICS = _WANTS_DIAGNOSTICS or bool(os.environ.get("ETL_DUMP_STATIONS"))
# SONDE DU CALENDRIER DE FONTE (probe.snow_calendar, 2026-11-23) : le module de neige seul, sur le forcage et les parametres du
# modele charge, pour une grille du facteur et du seuil de fonte ; calendrier de chaque variante contre la grille NEISIM, par troncon.
if _settings.get("probe.snow_calendar"):
    from meandre.probes.snow_calendar import load_reference, run_snow_calendar
    _ref_sc = load_reference([(_name, _n) for _name, _ids, _o, _n in _territories()], r["times"], f"{_paths.DERIVED_ROOT}/auxiliaires")
    run_snow_calendar(model, FORCING, td.day_of_year, r["times"], td.node_coords, td.territorial, _ref_sc, _settings.get("probe.snow_calendar"), station_idx=td.station_idx, territories=_territories())
    raise SystemExit(0)
# SONDE DES ENTREES DE LA COLONNE (probe.column_inputs, 2026-12-07) : neige et ETP seules, une fois, pour les bancs de colonne hors pilote ; puis arret.
if _settings.get("probe.column_inputs"):
    from meandre.probes.column_inputs import run_column_inputs
    run_column_inputs(model, FORCING, td.day_of_year, r["times"], td.node_coords, td.territorial, td.graph, td.station_idx, r.get("station_ids", []), td.q_obs, _settings.get("probe.column_inputs"))
    raise SystemExit(0)
# BANC FICTIF EN UN SEUL PROCESSUS (bench.variants, 2026-11-03) : le modele charge une fois, chaque
# variante et son temoin sans orages simules en memoire, grandeurs par troncon ; puis arret.
if _settings.get("bench.variants"):
    from meandre.probes.synthetic_bench import run_bench

    def _bench_simulate(forcing):
        with torch.no_grad():
            return model.simulate(forcing=forcing, initial_state=HydroState.zeros(n_nodes, device=DEVICE),
                                  graph=td.graph, node_coords=td.node_coords, territorial=td.territorial,
                                  withdrawals=td.withdrawals, day_of_year=td.day_of_year, return_diagnostics=True)[2]
    run_bench(_bench_simulate, model, FORCING, r["times"], td.territorial.get_physical("area_km2_local").float().cpu().numpy(), _settings.get("bench.variants"), _settings.get("bench.output"))
    raise SystemExit(0)
# BANC SUR DEBITS REELS (bench.real_variants, 2026-11-04) : le domaine charge une fois, chaque variante
# simulee en memoire sur le forcage reel ; debits aux stations de la periode d'evaluation ecrits comme
# --dump-q, sans recharger le domaine (une passe provinciale en moins de chargement par variante).
if _settings.get("bench.real_variants"):
    from meandre.probes.synthetic_bench import run_real_variants

    _HO_b = os.environ.get("ETL_HELDOUT", "2022-01-01,2024-12-31").split(",")
    _sl_b = (r["times"] >= _HO_b[0].strip()) & (r["times"] <= _HO_b[1].strip())
    _slt_b = torch.tensor(_sl_b.values if hasattr(_sl_b, "values") else _sl_b, device=DEVICE)
    _qo_b_src = _qo_full if _fold_test is not None else td.q_obs
    _qo_b = _qo_b_src[np.flatnonzero(_sl_b)[0] - td.train_slice.start : np.flatnonzero(_sl_b)[-1] - td.train_slice.start + 1].cpu().numpy()

    def _bench_q(forcing=None):
        with torch.no_grad():
            _Qb, _ = model.simulate(forcing=FORCING if forcing is None else forcing, initial_state=HydroState.zeros(n_nodes, device=DEVICE),
                                    graph=td.graph, node_coords=td.node_coords, territorial=td.territorial,
                                    withdrawals=td.withdrawals, day_of_year=td.day_of_year)
        return _Qb[_slt_b][:, td.station_idx].cpu().numpy(), _qo_b
    from meandre.training import loss as _lmod_b
    _lf_b = r["loss_fn"]
    _terms_b = {"kge": (_lf_b.w_kge, _lmod_b.differentiable_kge_loss), "pbias": (_lf_b.w_pbias, _lmod_b.differentiable_pbias_loss),
                "log_mse": (getattr(_lf_b, "w_log_mse", 0.0), _lmod_b.differentiable_log_mse_loss),
                "etiage": (getattr(_lf_b, "w_low_flow", 0.0), _lmod_b.differentiable_low_flow_loss),
                "fdc_bas": (getattr(_lf_b, "w_fdc_low", 0.0), _lmod_b.differentiable_fdc_low_loss)}

    def _bench_score(qs, qo):
        """Perte d'evaluation, memes termes et memes poids que la ligne PERTE du pilote, et KGE median."""
        qs_t, qo_t = torch.as_tensor(qs).float(), torch.as_tensor(qo).float()
        parts, kges = {k: [] for k, (w, _) in _terms_b.items() if w > 0}, []
        for s_ in range(qs_t.shape[1]):
            v_ = ~torch.isnan(qo_t[:, s_]) & ~torch.isnan(qs_t[:, s_])
            if v_.sum() < 60:
                continue
            kges.append(1.0 - float(_lmod_b.differentiable_kge_loss(qo_t[v_, s_], qs_t[v_, s_])))
            for k_ in parts:
                w_, f_ = _terms_b[k_]
                parts[k_].append(w_ * float(f_(qo_t[v_, s_], qs_t[v_, s_])))
        tot = sum(np.mean(x) for x in parts.values())
        return f"perte {tot:.4f} | " + " | ".join(f"{k_} {np.mean(x):.4f}" for k_, x in parts.items()) + f" | KGE median {np.median(kges):.4f}"
    run_real_variants(_bench_q, model, r["times"][_sl_b], r.get("station_ids", []), _settings.get("bench.real_variants"), _settings.get("bench.output"), score=_bench_score, forcing=FORCING, forcing_dates=r["times"])
    raise SystemExit(0)
with torch.no_grad():
    if _WANTS_DIAGNOSTICS:
        Q, _, _DIAG = model.simulate(
            forcing=FORCING, initial_state=HydroState.zeros(n_nodes, device=DEVICE),
            graph=td.graph, node_coords=td.node_coords, territorial=td.territorial,
            withdrawals=td.withdrawals, day_of_year=td.day_of_year, return_diagnostics=True)
    elif os.environ.get("ETL_EVAL_FROM"):
        # PASSE COURTE (2026-12-03) : ne simuler que de cette date a la fin de la tenue de cote. Le debut sert de rechauffement et le reste du
        # debit, hors fenetre, vaut NaN. Elle remplace 25 ans par 5 pour des campagnes de parametres jugees sur trois ans.
        from meandre.run.parameter_copies import window
        _w0, _w1 = window(r["times"], os.environ["ETL_EVAL_FROM"], os.environ.get("ETL_HELDOUT", "2022-01-01,2024-12-31").split(",")[1].strip())
        _fw = type(FORCING)(FORCING._host[_w0:_w1], FORCING._device) if hasattr(FORCING, "_host") else FORCING[_w0:_w1]
        _qw, _ = model.simulate(forcing=_fw, initial_state=HydroState.zeros(n_nodes, device=DEVICE),
                                graph=td.graph, node_coords=td.node_coords, territorial=td.territorial,
                                withdrawals=td.withdrawals.slice(_w0, _w1), day_of_year=td.day_of_year[_w0:_w1])
        Q = torch.full((len(r["times"]), _qw.shape[1]), float("nan"), dtype=_qw.dtype, device=_qw.device)
        Q[_w0:_w1] = _qw
        print(f"[etl] passe courte : {_w1 - _w0} jours simules au lieu de {len(r['times'])}")
    else:
        Q, _ = model.simulate(forcing=FORCING, initial_state=HydroState.zeros(n_nodes, device=DEVICE),
                              graph=td.graph, node_coords=td.node_coords, territorial=td.territorial,
                              withdrawals=td.withdrawals, day_of_year=td.day_of_year)
times = r["times"]
# Parametres de sol appris (profil declare, `learn`) : valeur finale en unites lisibles.
for _nm in getattr(model.vertical_column, "_soil_learn_names", ()):
    _v = float(torch.exp(getattr(model.vertical_column, _nm)))
    print(f"[etl] sol appris {_nm} : {_v:.3e} (unites internes)" + (f" = {_v * 24000:.2f} mm/j" if _nm.endswith("ceiling") else f" = {_v / 24:.2f} j" if _nm.endswith("tau") else ""))
# Le tenu de côté suit le découpage : par défaut ce qui suit la validation
# (2022-2024), sinon ETL_HELDOUT="debut,fin". Voir territory_data : la fenêtre historique
# est un juge biaisé (été 30 % plus humide que la période de sélection).
_HO = os.environ.get("ETL_HELDOUT", "2022-01-01,2024-12-31").split(",")
sl = (times >= _HO[0].strip()) & (times <= _HO[1].strip())
print(f"[etl] tenu de côté : {_HO[0].strip()} .. {_HO[1].strip()}")
slt = torch.tensor(sl.values if hasattr(sl, "values") else sl, device=DEVICE)
Qs = Q[slt][:, td.station_idx].cpu()
t0 = td.train_slice.start
_qo_eval = _qo_full if _fold_test is not None else td.q_obs
qo_test = _qo_eval[np.flatnonzero(sl)[0] - t0 : np.flatnonzero(sl)[-1] - t0 + 1].cpu()
ks = []
for s in range(Qs.shape[1]):
    v = ~torch.isnan(qo_test[:, s]) & ~torch.isnan(Qs[:, s])
    if v.sum() < 60: continue
    ks.append(float(kge_fn(qo_test[v, s], Qs[v, s])))
ks = np.array(ks)
print(f"\n[etl] HELD-OUT {_HO[0].strip()[:4]}-{_HO[1].strip()[:4]} {REG}: n={len(ks)} | médian {np.median(ks):.4f} | mean {ks.mean():.4f}")
# PERTE SUR LA FENÊTRE D'ÉVALUATION (2026-10-09) : les modèles se comparent sur la fonction de
# perte, mêmes termes de débit et mêmes poids que la validation, jamais sur le KGE.
from meandre.training import loss as _lmod
_lf = r["loss_fn"]
_terms_ho = {"kge": (_lf.w_kge, _lmod.differentiable_kge_loss), "pbias": (_lf.w_pbias, _lmod.differentiable_pbias_loss),
              "log_mse": (getattr(_lf, "w_log_mse", 0.0), _lmod.differentiable_log_mse_loss),
              "etiage": (getattr(_lf, "w_low_flow", 0.0), _lmod.differentiable_low_flow_loss),
              "fdc_bas": (getattr(_lf, "w_fdc_low", 0.0), _lmod.differentiable_fdc_low_loss)}
_sum_ho = {k: [] for k, (w, _) in _terms_ho.items() if w > 0}
# Minimums d'été : sur la série continue de la fenêtre, avec son calendrier.
_w_sm = getattr(_lf, "w_summer_min", 0.0)
if _w_sm > 0:
    import pandas as _pdsm
    _sum_ho["summer_min"] = []
    _sm_ho = _lmod.differentiable_summer_min_loss(qo_test.float(), Qs.float(), torch.tensor(_pdsm.DatetimeIndex(times[sl]).dayofyear.to_numpy()))
_node_ho = []
_st_nodes = td.station_idx.cpu().numpy()
for s in range(Qs.shape[1]):
    v = ~torch.isnan(qo_test[:, s]) & ~torch.isnan(Qs[:, s])
    if v.sum() < 60: continue
    _node_ho.append(int(_st_nodes[s]))
    for k in _sum_ho:
        if k == "summer_min":
            _sum_ho[k].append(_w_sm * float(_sm_ho[s]))
            continue
        w, f = _terms_ho[k]
        _sum_ho[k].append(w * float(f(qo_test[v, s].float(), Qs[v, s].float())))
_tot_ho = sum(np.mean(x) for x in _sum_ho.values())
print(f"[etl] PERTE {_HO[0].strip()[:4]}-{_HO[1].strip()[:4]} {REG} (termes de debit ponderes, moyenne des stations) : total {_tot_ho:.4f} | "
      + " | ".join(f"{k} {np.mean(x):.4f}" for k, x in _sum_ho.items()))
# En mode domaine, la meme perte par territoire, sur ses seules stations, pour la comparer
# aux modeles territoriaux.
if DOMAIN:
    _node_ho = np.array(_node_ho)
    for _name, _, _o, _n in _territories():
        _m = (_node_ho >= _o) & (_node_ho < _o + _n)
        if not _m.any():
            print(f"[etl] PERTE {_HO[0].strip()[:4]}-{_HO[1].strip()[:4]} {_name} : aucune station evaluable")
            continue
        _parts = {k: float(np.mean(np.array(x)[_m])) for k, x in _sum_ho.items()}
        print(f"[etl] PERTE {_HO[0].strip()[:4]}-{_HO[1].strip()[:4]} {_name} ({int(_m.sum())} stations) : total {sum(_parts.values()):.4f} | "
              + " | ".join(f"{k} {v:.4f}" for k, v in _parts.items()))
# PAR ANNÉE DE LA FENÊTRE (2026-10-09, R355) : KGE médian des stations et rapport simulé sur
# observé de juillet-août, année par année, pour qu'un verdict ne repose pas sur un été.
import pandas as _pdho
_idx_ho = _pdho.DatetimeIndex(np.asarray(times)[np.asarray(sl)])
_ann, _month_ho = _idx_ho.year.to_numpy(), _idx_ho.month.to_numpy()
_lig = []
for _a in sorted(set(_ann)):
    _ka, _ea = [], []
    for s in range(Qs.shape[1]):
        _ok = ~torch.isnan(qo_test[:, s]) & ~torch.isnan(Qs[:, s])
        _m = torch.tensor(_ann == _a) & _ok
        if _m.sum() >= 120:
            _ka.append(float(kge_fn(qo_test[_m, s], Qs[_m, s])))
        _me = torch.tensor((_ann == _a) & np.isin(_month_ho, (7, 8))) & _ok
        if _me.sum() >= 40 and float(qo_test[_me, s].mean()) > 0:
            _ea.append(float(Qs[_me, s].mean() / qo_test[_me, s].mean()))
    if _ka:
        _lig.append(f"{_a} KGE {np.median(_ka):.3f} ete {np.median(_ea) if _ea else float('nan'):.2f}")
print(f"[etl] PAR ANNEE {REG} (mediane des stations ; ete = juillet-aout sim/obs) : " + " | ".join(_lig))

# FORME DE L'HYDROGRAMME, A COTE DU KGE (Essi, 2026-09-05 : « un modele hydrologique
# incapable de modeliser l'hydrologie a une seule destination : la poubelle »). La flotte
# du 4 septembre rendait des KGE de 0,67 a 0,82 avec des plateaux d'ete de 30 a 116 jours
# a 0,8 fois le debit median, sur 20 a 45 % des jours contre 3 a 14 % dans l'observe ;
# aucun chiffre ne le disait. Mesure par station puis mediane : part de jours plats
# (variation relative < 1 % d'un jour a l'autre), la meme part dans l'observe, part en
# ete (juin a septembre), plus longue suite plate, rapport des pointes annuelles et du
# quantile 99 simule sur observe. VERDICT explicite : FORME REFUSEE si la platitude
# simulee depasse le double de l'observee ou si une suite plate depasse 30 jours.
import pandas as _pd
_tsl = _pd.DatetimeIndex(np.asarray(times)[np.asarray(sl)])
_month, _an = _tsl.month.to_numpy(), _tsl.year.to_numpy()
_f_flat, _f_flat_o, _f_summer, _f_summer_o, _f_next, _f_peak, _f_q99 = [], [], [], [], [], [], []
for s in range(Qs.shape[1]):
    _o = qo_test[:, s].numpy().astype(float)
    _s = Qs[:, s].numpy().astype(float)
    _m = np.isfinite(_o) & np.isfinite(_s)
    if _m.sum() < 365:
        continue
    _ps = np.abs(np.diff(_s)) / np.maximum(_s[:-1], 1e-9) < 0.01
    _po = np.abs(np.diff(_o)) / np.maximum(_o[:-1], 1e-9) < 0.01
    _mm = _m[:-1] & _m[1:]
    _summer = np.isin(_month[:-1], (6, 7, 8, 9)) & _mm
    _f_flat.append(_ps[_mm].mean()); _f_flat_o.append(_po[_mm].mean())
    if _summer.any():
        _f_summer.append(_ps[_summer].mean()); _f_summer_o.append(_po[_summer].mean())
    _n = _mx = 0
    for _c in _ps[_mm]:
        _n = _n + 1 if _c else 0
        _mx = max(_mx, _n)
    _f_next.append(_mx)
    _peaks = [np.nanmax(_s[_m & (_an == a)]) / np.nanmax(_o[_m & (_an == a)])
             for a in np.unique(_an[_m]) if (_m & (_an == a)).sum() > 300 and np.nanmax(_o[_m & (_an == a)]) > 0]
    if _peaks:
        _f_peak.append(np.median(_peaks))
    _f_q99.append(np.nanquantile(_s[_m], 0.99) / max(np.nanquantile(_o[_m], 0.99), 1e-9))
if _f_flat:
    _flat, _flat_o = 100 * np.median(_f_flat), 100 * np.median(_f_flat_o)
    _summer_s = 100 * np.median(_f_summer) if _f_summer else float("nan")
    _summer_o = 100 * np.median(_f_summer_o) if _f_summer_o else float("nan")
    _rest = int(np.median(_f_next))
    _refused = (_flat > 2 * max(_flat_o, 1.0)) or (_rest > 30)
    print(f"[etl] FORME {REG} (tenu de cote, mediane des stations) : plat {_flat:.1f} % (obs {_flat_o:.1f} %) "
          f"| ete {_summer_s:.1f} % (obs {_summer_o:.1f} %) | plus longue suite plate {_rest} j "
          f"| pointes sim/obs {np.median(_f_peak) if _f_peak else float('nan'):.2f} | q99 sim/obs {np.median(_f_q99):.2f}")
    print(f"[etl] VERDICT DE FORME {REG} : {'FORME REFUSEE (plateaux)' if _refused else 'forme acceptable'} "
          f"| regle : platitude simulee > 2 x observee ou suite plate > 30 j")

# SCORE SUR LES JOURS REELLEMENT MESURES (R19, 2026-08-21).
# Le CEHQ publie a cote de chaque debit une remarque, et deux de ses codes disent que la
# valeur n'est pas une lecture de courbe de tarage : `E` (estimee) et `R` (corrigee pour
# effet de refoulement, donc sous glace). Mesure sur les 16 stations d'OUTV en tenue de
# cote : janvier 85.4 %, fevrier 87.3 %, mars 60.8 %, decembre 47.0 %, avril 9.5 %, zero
# de mai a octobre -- 21.3 % de la periode entiere. Une part de ce qu'on appelle l'erreur
# du modele en hiver est donc un desaccord avec la reconstruction d'un hydrologue.
# Ce bloc rejoue le MEME score en ne gardant que les jours mesures. L'ecart entre les
# deux chiffres est la part du classement qui repose sur des valeurs reconstruites.
# Enveloppe : un diagnostic ne doit JAMAIS couter l'evaluation qui le precede.
try:
    import duckdb as _dqf
    import pandas as _pdm   # aussi utilise par les blocs suivants
    _cf = _dqf.connect(_paths.data_path("quebec", f"{REG}.duckdb"), read_only=True)
    if "reconstructed" in [c[0] for c in _cf.execute("DESCRIBE observations").fetchall()]:
        _fl = _cf.execute(
            "SELECT station_id, date, reconstructed FROM observations "
            "WHERE reconstructed IS NOT NULL").df()
        _cf.close()
        _sids = r.get("station_ids")
        if _sids and len(_sids) == qo_test.shape[1] and len(_fl):
            _fl["station_id"] = _fl.station_id.astype(str)
            _piv = _fl.pivot_table(index="date", columns="station_id",
                                   values="reconstructed", aggfunc="first")
            _days = _pdm.DatetimeIndex(
                times[np.flatnonzero(sl)[0]:np.flatnonzero(sl)[-1] + 1]).normalize()
            _piv.index = _pdm.DatetimeIndex(_piv.index).normalize()
            _rec = _piv.reindex(index=_days, columns=_sids).to_numpy()
            _measured = (_rec == False)   # noqa: E712 -- NaN (pas de drapeau) exclu aussi
            _ks2, _ksh = [], []
            for _s in range(Qs.shape[1]):
                _v = (~torch.isnan(qo_test[:, _s]) & ~torch.isnan(Qs[:, _s])).numpy()
                _vm = _v & _measured[:, _s]
                if _v.sum() >= 60:
                    _ks2.append(float(kge_fn(qo_test[_v, _s], Qs[_v, _s])))
                if _vm.sum() >= 60:
                    _ksh.append(float(kge_fn(qo_test[_vm, _s], Qs[_vm, _s])))
            if _ksh:
                print(f"[etl] score sur les jours MESURES seulement (drapeaux CEHQ) : "
                      f"n={len(_ksh)} | median {np.median(_ksh):.4f} "
                      f"(contre {np.median(_ks2):.4f} tous jours confondus, "
                      f"ecart {np.median(_ksh)-np.median(_ks2):+.4f})")
                print(f"        jours reconstruits ecartes : "
                      f"{100*(1-_measured.sum()/max(np.isfinite(_rec.astype(float)).sum(),1)):.1f} % "
                      f"des jours drapeautes de la tenue de cote")
    else:
        _cf.close()
        print("[etl] drapeaux CEHQ absents de la base "
              "(lancer meandre/adapters/physitel/builders/ingest_cehq_flags.py)")
except Exception as _efl:
    print(f"[etl] score sur jours mesures : impossible ({type(_efl).__name__}: {_efl})")

# ETL_DUMP_Q=<chemin.npz> : sauve les series simulees et observees aux stations de la
# tenue de cote. Sert a la PROPAGATION D'ENSEMBLE de la 1.0 (decision d'Essi,
# 2026-08-24 : le resultat probabiliste doit etre probant, donc l'incertitude de
# FORCAGE entre dans la chaine) : le meme checkpoint est evalue une fois par membre
# PyGMET (JOINT_FX_SUFFIX=-ensNNN) et les enveloppes se combinent hors ligne.
if os.environ.get("ETL_DUMP_Q"):
    _extra = {}
    # Si la tete quantile est chargee (ETL_QUANTILE + point de reprise q1), on sauve
    # aussi l'ENVELOPPE aux stations : c'est elle qui alimente la dimension percentile
    # du store zarr des hydrogrammes de la carte (contrat feuillage : indexers).
    if getattr(model, "use_quantile_head", False) and getattr(model, "quantile_head", None) is not None:
        with torch.no_grad():
            _spq = model.spatial_encoder(td.node_coords, td.territorial.to_tensor())
            _pq = torch.stack([getattr(_spq, k) for k in _spq.__dataclass_fields__
                               if torch.is_tensor(getattr(_spq, k))
                               and getattr(_spq, k).shape[:1] == (n_nodes,)], dim=1)
            # Aux stations seulement : la tete est independante par troncon, et l'enveloppe
            # du Quebec entier ne tient pas dans 8 Go.
            _ist = torch.as_tensor(td.station_idx, device=_pq.device)
            _qst = Q[slt].to(_pq.device)[:, _ist]
            _quant_st = model.quantile_head(_pq[_ist], _qst).cpu().numpy()   # (T, n_st, K)
        _extra["q_quantiles"] = _quant_st.astype(np.float32)
        _extra["quantile_taus"] = np.array(getattr(model.quantile_head, "taus",
                                                   [0.05, 0.10, 0.25, 0.75, 0.90, 0.95]))
        print(f"[etl] enveloppe quantile sauvee aussi ({_quant_st.shape})")
    np.savez_compressed(os.environ["ETL_DUMP_Q"],
                        q_sim=Qs.numpy(), q_obs=qo_test.numpy(),
                        station_ids=np.array(r.get("station_ids", []), dtype=object),
                        dates=np.array([str(times[i])[:10] for i in
                                        range(np.flatnonzero(sl)[0], np.flatnonzero(sl)[-1] + 1)]),
                        **_extra)
    print(f"[etl] series Q sauvees : {os.environ['ETL_DUMP_Q']}")

# ETL_DUMP_STATIONS=<chemin.npz> : series JOURNALIERES des diagnostics aux seuls noeuds
# portant une station (2026-10-23). Les moyennes mensuelles d'ETL_DUMP_REACH ne permettent
# pas de lire un orage, et c'est ce qu'il faut pour nommer le chemin qui porte la reponse
# rapide : part de surface (ruissellement de saturation et hortonien) contre part laterale
# (drainage de la couche 2), en regard de l'humidite de surface theta1. Au tronçon de la
# station et en moyenne sur son bassin (prefixe basin_). Sur un grand territoire, poser
# MEANDRE_DIAG_CPU=1 : sinon les diagnostics de toute la periode ne tiennent pas sur la carte.
if os.environ.get("ETL_DUMP_STATIONS"):
    _dg_st = globals().get("_DIAG")
    if _dg_st is None:
        print("[etl] ETL_DUMP_STATIONS sans diagnostics : poser MEANDRE_DIAG_CPU=1 (rien n'est ecrit)")
    else:
        # L'indice doit etre sur le processeur : la tranche est deja rapatriee par .cpu().
        _ist = torch.as_tensor(td.station_idx, dtype=torch.long).cpu()
        _i0, _i1 = int(np.flatnonzero(sl)[0]), int(np.flatnonzero(sl)[-1]) + 1
        _outputs = {}
        # Moyennes de BASSIN (2026-10-24) : un état ou un flux au seul tronçon exutoire ne dit pas
        # ce que produit le bassin. Poids : aire locale des tronçons en amont de chaque station.
        _src, _dst = td.graph.edge_index[0].cpu().numpy(), td.graph.edge_index[1].cpu().numpy()
        _par = {}
        for _a, _b in zip(_src, _dst):
            _par.setdefault(int(_b), []).append(int(_a))
        _area = td.territorial.get_physical("area_km2_local").float().cpu().numpy()
        _W = np.zeros((len(td.station_idx), n_nodes), dtype=np.float32)
        for _k, _n0 in enumerate(torch.as_tensor(td.station_idx).cpu().tolist()):
            _vus, _stack = {int(_n0)}, [int(_n0)]
            while _stack:
                for _p in _par.get(_stack.pop(), []):
                    if _p not in _vus:
                        _vus.add(_p)
                        _stack.append(_p)
            _ix = np.fromiter(_vus, int)
            _W[_k, _ix] = _area[_ix] / _area[_ix].sum()
        _Wt = torch.from_numpy(_W.T)
        # Pluie et neige du forçage, moyennées sur la même aire que les flux.
        _outputs["basin_precipitation"] = (FORCING[_i0:_i1, :, 0].detach().cpu().float() @ _Wt).numpy()
        # Forçage entier et attributs du territoire moyennés sur le bassin (2026-12-07) : entrées de la colonne à lois apprises éprouvée hors pilote (meandre/vertical/learned_column.py).
        _outputs["basin_forcing"] = torch.stack([FORCING[_i0:_i1, :, _c].detach().cpu().float() @ _Wt for _c in range(FORCING.shape[-1])], dim=-1).numpy()
        _outputs["basin_attributes"] = (torch.from_numpy(_W) @ td.territorial.to_tensor().detach().cpu().float()).numpy()
        _outputs["basin_area_km2"] = (np.where(_W > 0, 1.0, 0.0) * _area[None, :]).sum(axis=1).astype(np.float32)
        for _att in ("theta1", "theta2", "theta3", "prod_surf", "prod_hypo", "prod_base", "q_baseflow",
                     "lateral_mm", "layer3_lateral", "swe", "recharge", "s_gw", "etr", "etr1", "etr2", "etr3", "frost_depth_cm", "snowmelt", "etp", "etp_reach"):
            _v = getattr(_dg_st, _att, None)
            if _v is None or not hasattr(_v, "shape") or _v.shape[-1] != n_nodes:
                print(f"[etl] diagnostics aux stations : {_att} absent")
                continue
            _vv = _v[_i0:_i1].detach().cpu().float()
            _outputs[_att] = _vv[:, _ist].numpy().astype(np.float32)
            _outputs[f"basin_{_att}"] = (_vv @ _Wt).numpy().astype(np.float32)
        np.savez_compressed(os.environ["ETL_DUMP_STATIONS"],
                            station_ids=np.array(r.get("station_ids", []), dtype=object),
                            dates=np.array([str(times[i])[:10] for i in range(_i0, _i1)]),
                            **_outputs)
        print(f"[etl] diagnostics journaliers aux stations ({len(_outputs)} grandeurs) : "
              f"{os.environ['ETL_DUMP_STATIONS']}")

# ETL_DUMP_REACH=<chemin.npz> : cache PAR TRONCON pour le notebook marimo (demande
# d'Essi, 2026-08-24 : hydrogrammes, cartes de parametres NeRF, cartes d'effet des
# prelevements). Produit PAR LE PILOTE pour que le cache porte exactement le runtime
# du run (dette #6 : un checkpoint ne definit pas un modele ; les diagnostics annexes
# qui reconstruisaient la recette ont deja mesure un autre modele que le champion).
# Contenu : moyennes mensuelles de Q par troncon, moyenne annuelle, les 38 parametres
# du champ, coordonnees, prelevement net annuel par troncon.
if os.environ.get("ETL_DUMP_REACH"):
    with torch.no_grad():
        _Qr = Q.cpu().numpy()                                   # (T, n_noeuds)
        _month_R = _pdm.DatetimeIndex(times).month.to_numpy()
        _qm = np.stack([_Qr[_month_R == m].mean(axis=0) for m in range(1, 13)])
        _sp_d = model.spatial_encoder(td.node_coords, td.territorial.to_tensor())
        _field_names = {f"param_{k}": getattr(_sp_d, k).detach().cpu().numpy()
                   for k in _sp_d.__dataclass_fields__
                   if torch.is_tensor(getattr(_sp_d, k))
                   and getattr(_sp_d, k).shape[:1] == (n_nodes,)}
        # Le domaine provincial stocke les prelevements en creux (SparseWithdrawals) : sans
        # ces branches, le cache portait des prelevements nuls partout (2026-10-19).
        _wnet = (td.withdrawals.net.abs().sum(dim=0).cpu().numpy()
                 if hasattr(td.withdrawals, "net")
                 else td.withdrawals.abs_sum_net().cpu().numpy() if hasattr(td.withdrawals, "abs_sum_net")
                 else np.zeros(n_nodes))
        # BILAN SIGNE (demande d'Essi, 2026-09-08). prelev_net_abs est une SOMME sur les
        # pas de temps de la valeur absolue : elle perd le signe et n'a pas la dimension
        # d'un debit. Ici la moyenne journaliere signee, en m3/s, positive quand le troncon
        # recoit de l'eau (rejets), negative quand il en perd (prelevements), en surface et
        # dans la nappe. Rapportee au debit naturalise, c'est la fraction interpretable.
        _wmoy = (td.withdrawals.net.mean(dim=0).cpu().numpy()
                 if hasattr(td.withdrawals, "net")
                 else td.withdrawals.mean_net().cpu().numpy() if hasattr(td.withdrawals, "mean_net")
                 else np.zeros(n_nodes))
        _wgw = (td.withdrawals.net_gw.mean(dim=0).cpu().numpy()
                if getattr(td.withdrawals, "net_gw", None) is not None
                else td.withdrawals.mean_gw().cpu().numpy() if hasattr(td.withdrawals, "mean_gw")
                else np.zeros(n_nodes))
        # Serie mensuelle COMPLETE, pas seulement la climatologie (annotations
        # d'Essi, 2026-08-31) : la variance INTERANNUELLE devient calculable, ce
        # qu'exige l'analyse signal sur bruit -- l'effet des prelevements sur un
        # mois donne depasse-t-il l'ecart-type des memes mois calendaires sur la
        # periode ? ~4 Mo par region en float32.
        _tt_d = _pdm.DatetimeIndex(times)
        _month_key = _tt_d.year * 12 + _tt_d.month
        _month_u = _np_d = __import__('numpy').unique(_month_key)
        _qms = __import__('numpy').stack(
            [_Qr[_month_key == m].mean(axis=0) for m in _month_u])
    # FLUX VERTICAUX PAR TRONCON (demande d'Essi, 2026-09-06) : la carte doit pouvoir
    # colorer la recharge de la nappe et l'evapotranspiration reelle, pas seulement le
    # debit. Moyennes sur la periode simulee, converties en millimetres par an.
    _flux = {}
    _dg_r = globals().get("_DIAG")
    _month_r = _pdm.DatetimeIndex(times).month.to_numpy()
    # SERIE MENSUELLE de chaque grandeur, et non seulement sa climatologie (2026-09-17). La
    # climatologie perd l'interannuel : impossible d'y lire une annee seche, un classement
    # d'annees ou une anomalie, ce qu'une comparaison aux nappes mesurees demande. Le
    # journalier couterait 105 Mo par variable et par region, la serie mensuelle 3,5 Mo.
    for _att, _name, _cumulative in (("recharge", "recharge", True), ("etr", "etr", True),
                               ("swe", "swe", False), ("q_baseflow", "debit_base", True),
                               ("s_gw", "stock_nappe", False), ("wet_vol", "stock_mh", False),
                               # PROFONDEUR D'EAU : l'observable de l'altimetrie satellitaire.
                               # Elle se compare en ANOMALIES, l'elevation absolue demandant
                               # l'altitude du lit, donc c'est la serie mensuelle qui sert.
                               ("water_depth_m", "profondeur_eau", False),
                               ("etr_mh", "etr_mh", True),
                               ("capillary_rise", "remontee_capillaire", True)):
        _v = getattr(_dg_r, _att, None) if _dg_r is not None else None
        if _v is None or not hasattr(_v, "shape") or _v.shape[-1:] != (n_nodes,):
            continue
        _a = _v.detach().cpu().numpy()
        # Moyenne annuelle : un flux en millimetres par jour devient des millimetres par
        # an ; un STOCK comme l'equivalent en eau de la neige reste en millimetres, et
        # c'est son maximum annuel qui a un sens, pas sa moyenne.
        if _cumulative:
            _flux[f"{_name}_annuel"] = (_a.mean(axis=0) * 365.25).astype(np.float32)
        else:
            _years = _pdm.DatetimeIndex(times).year.to_numpy()
            _flux[f"{_name}_max_annuel"] = np.stack(
                [_a[_years == _y].max(axis=0) for _y in np.unique(_years)]).mean(axis=0).astype(np.float32)
        # Cycle saisonnier par noeud : douze valeurs, la climatologie mensuelle.
        _flux[f"{_name}_mensuel"] = np.stack(
            [_a[_month_r == _m].mean(axis=0) for _m in range(1, 13)]).astype(np.float32)
        # Serie mensuelle, un point par mois de la simulation : porte l'interannuel.
        _flux[f"{_name}_mois_serie"] = np.stack(
            [_a[_month_key == _m].mean(axis=0) for _m in _month_u]).astype(np.float32)
    # ETL_DUMP_NAPPE=<chemin.npz> : stock souterrain, recharge et debit de base JOURNALIERS
    # aux noeuds portant un puits du reseau de suivi. La mesure du reseau est une profondeur
    # sous le repere du tubage : seules les VARIATIONS se comparent, jamais l'absolu.
    if os.environ.get("ETL_DUMP_NAPPE") and _dg_r is not None and _dg_r.s_gw is not None:
        import pandas as _pdn
        _pu = _pdn.read_parquet(f"{_paths.DERIVED_ROOT}/auxiliaires/rsesq-puits.parquet")
        _pu = _pu[_pu.region == REG]
        if len(_pu):
            _idx = _pu.node_idx.to_numpy()
            np.savez_compressed(os.environ["ETL_DUMP_NAPPE"],
                                puits=_pu.puits.to_numpy().astype(str),
                                node_idx=_idx.astype(np.int32),
                                distance_km=_pu.distance_km.to_numpy().astype(np.float32),
                                dates=np.array([str(_t)[:10] for _t in times]),
                                s_gw=_dg_r.s_gw.cpu().numpy()[:, _idx].astype(np.float32),
                                recharge=_dg_r.recharge.cpu().numpy()[:, _idx].astype(np.float32),
                                q_baseflow=_dg_r.q_baseflow.cpu().numpy()[:, _idx].astype(np.float32),
                                # Profondeur de la surface libre : la seule grandeur
                                # DIRECTEMENT comparable au niveau mesure dans un puits.
                                **({"profondeur_nappe": _dg_r.water_table_depth.cpu().numpy()[:, _idx].astype(np.float32)}
                                   if getattr(_dg_r, "water_table_depth", None) is not None else {}))
            print(f"[etl] nappe sauvee aux {len(_pu)} puits du reseau : {os.environ['ETL_DUMP_NAPPE']}")
        else:
            print(f"[etl] aucun puits du reseau dans {REG}")

    # SERIE JOURNALIERE COMPLETE, dans un fichier a part (decision d'Essi, 2026-09-17 :
    # « le disque D est la pour ca »). Une simulation coute des heures ; en jeter le pas de
    # temps oblige a tout refaire des qu'une question demande l'interannuel ou le calendrier,
    # ce qui est arrive le jour meme avec les nappes mesurees. Environ 105 Mo par variable et
    # par region en float32. Le cache principal, lui, reste leger pour la carte et le rapport.
    _daily = {}
    for _att, _name in (("recharge", "recharge"), ("etr", "etr"), ("etp", "etp"), ("swe", "swe"),
                       ("q_baseflow", "debit_base"), ("s_gw", "stock_nappe"),
                       ("wet_vol", "stock_mh"), ("etr_mh", "etr_mh"),
                       ("theta1", "theta1"), ("theta2", "theta2"), ("theta3", "theta3"),
                       ("untreated_time", "temps_non_traite"),
                       # Partition de la production laterale : sans elle on ne peut pas dire
                       # par quel chemin le modele soutient ses etiages, donc si sa reponse
                       # a un prelevement en basses eaux vient du bon reservoir.
                       ("prod_surf", "prod_surf"), ("prod_hypo", "prod_hypo"),
                       ("prod_base", "prod_base"), ("water_table_depth", "profondeur_nappe"),
                       ("etr_water_table", "etr_nappe")):
        _v = getattr(_dg_r, _att, None) if _dg_r is not None else None
        if _v is None or not hasattr(_v, "shape") or _v.shape[-1:] != (n_nodes,):
            continue
        _daily[_name] = _v.detach().cpu().numpy().astype(np.float32)
    # Sans diagnostics (ETL_DUMP_REACH_DIAG=0), le debit journalier seul reste ecrit : la carte en a besoin.
    if _daily or os.environ.get("ETL_DUMP_REACH_DIAG", "1") == "0":
        _fj = os.environ["ETL_DUMP_REACH"]
        _fj = _fj[:-4] + "-journalier.npz" if _fj.endswith(".npz") else _fj + "-journalier.npz"
        np.savez_compressed(_fj, dates=np.array([str(_t)[:10] for _t in times]),
                            q=_Qr.astype(np.float32), **_daily)
        print(f"[etl] series journalieres sauvees ({len(_daily) + 1} grandeurs) : {_fj} "
              f"({os.path.getsize(_fj) / 1e6:.0f} Mo)")

    np.savez_compressed(os.environ["ETL_DUMP_REACH"],
                        **_flux,
                        q_mensuel=_qm.astype(np.float32),
                        q_annuel=_Qr.mean(axis=0).astype(np.float32),
                        q_mois_serie=_qms.astype(np.float32),
                        mois_serie=_month_u.astype(np.int32),
                        coords=td.node_coords.cpu().numpy(),
                        # Appariement station-troncon : il existait a l'execution mais
                        # n'etait enregistre nulle part, ce qui interdisait de confronter
                        # une signature mesuree par station a un attribut de troncon.
                        station_idx=td.station_idx.cpu().numpy().astype(np.int32),
                        station_area_ratio=(td.station_area_ratio.cpu().numpy() if getattr(td, 'station_area_ratio', None) is not None else np.ones(len(td.station_idx), dtype=np.float32)),
                        # Topologie du reseau : sans elle on ne peut pas moyenner un
                        # attribut de troncon sur le BASSIN AMONT d'une station, or une
                        # signature de station integre tout son amont. Comparer une
                        # signature integree a un attribut ponctuel n'a pas de sens.
                        edge_index=td.graph.edge_index.cpu().numpy().astype(np.int32),
                        prelev_net_abs=_wnet.astype(np.float32),
                        prelev_net_moyen=_wmoy.astype(np.float32),
                        prelev_gw_moyen=_wgw.astype(np.float32),
                        **{k: v.astype(np.float32) for k, v in _field_names.items()})
    print(f"[etl] cache par troncon sauve : {os.environ['ETL_DUMP_REACH']} "
          f"({len(_field_names)} champs de parametres)")

    # PASSE NATURALISEE, avec les MEMES POIDS (ETL_DUMP_NATUREL=1).
    #
    # C'est la seule facon de calculer un effet RELATIF des prelevements : sans elle on
    # n'affiche qu'un volume preleve, pas sa part du debit. Et elle doit vivre ICI plutot
    # que dans un script annexe, pour la raison que le commentaire ci-dessus donne deja :
    # un cache produit ailleurs porte une autre recette que le run, et mesure alors un
    # autre modele. Le 2026-09-15, le script annexe employait la recette des champions de
    # juillet, incompatible avec celle du socle.
    #
    # Ne pas confondre avec ETL_SANS_PREVEL, qui met les prelevements a zero pour TOUT le
    # run, entrainement compris : un modele cale sans prelevements les a deja absorbes
    # dans ses parametres, et les mettre a zero ensuite ne renaturalise rien.
    #
    # Le fichier naturalise ne porte que les grandeurs derivees du debit et les
    # coordonnees : les parametres du champ sont IDENTIQUES puisque les poids le sont, et
    # les prelevements y sont nuls par construction.
    if os.environ.get("ETL_DUMP_NATUREL", "0") == "1":
        _base = os.environ["ETL_DUMP_REACH"]
        _natural_output = _base[:-4] + "-sans.npz" if _base.endswith(".npz") else _base + "-sans.npz"
        from meandre.routing.withdrawals import WithdrawalData as _WD
        with torch.no_grad():
            _Qn, _ = model.simulate(
                forcing=FORCING, initial_state=HydroState.zeros(n_nodes, device=DEVICE),
                graph=td.graph, node_coords=td.node_coords, territorial=td.territorial,
                withdrawals=(td.withdrawals.empty_like() if hasattr(td.withdrawals, "empty_like")
                             else _WD.zeros_like(td.withdrawals)), day_of_year=td.day_of_year)
        _Qn = _Qn.cpu().numpy()
        _qmn = np.stack([_Qn[_month_R == m].mean(axis=0) for m in range(1, 13)])
        _qmsn = np.stack([_Qn[_month_key == m].mean(axis=0) for m in _month_u])
        np.savez_compressed(_natural_output,
                            q_mensuel=_qmn.astype(np.float32),
                            q_annuel=_Qn.mean(axis=0).astype(np.float32),
                            q_mois_serie=_qmsn.astype(np.float32),
                            mois_serie=_month_u.astype(np.int32),
                            coords=td.node_coords.cpu().numpy(),
                        # Appariement station-troncon : il existait a l'execution mais
                        # n'etait enregistre nulle part, ce qui interdisait de confronter
                        # une signature mesuree par station a un attribut de troncon.
                        station_idx=td.station_idx.cpu().numpy().astype(np.int32),
                        station_area_ratio=(td.station_area_ratio.cpu().numpy() if getattr(td, 'station_area_ratio', None) is not None else np.ones(len(td.station_idx), dtype=np.float32)),
                        # Topologie du reseau : sans elle on ne peut pas moyenner un
                        # attribut de troncon sur le BASSIN AMONT d'une station, or une
                        # signature de station integre tout son amont. Comparer une
                        # signature integree a un attribut ponctuel n'a pas de sens.
                        edge_index=td.graph.edge_index.cpu().numpy().astype(np.int32),
                            prelev_net_abs=np.zeros(n_nodes, dtype=np.float32),
                            prelev_net_moyen=np.zeros(n_nodes, dtype=np.float32),
                            prelev_gw_moyen=np.zeros(n_nodes, dtype=np.float32))
        # Debit naturalise journalier : les hydrogrammes de la carte superposent les deux
        # series, et l'influence en etiage se calcule sur des debits journaliers.
        _fjn = _natural_output[:-4] + "-journalier.npz"
        np.savez_compressed(_fjn, dates=np.array([str(_t)[:10] for _t in times]),
                            q=_Qn.astype(np.float32))
        print(f"[etl] debit naturalise journalier sauve : {_fjn}")
        _eff = 100.0 * (_Qr.mean(axis=0) - _Qn.mean(axis=0)) / np.clip(_Qn.mean(axis=0), 1e-6, None)
        _large = _Qn.mean(axis=0) > 1.0
        print(f"[etl] cache naturalise sauve : {_natural_output}")
        print(f"[etl] effet des prelevements : {int((_eff[_large] > 1).sum())} tronçons en "
              f"hausse de plus de 1 %, {int((_eff[_large] < -1).sum())} en baisse, sur "
              f"{int(_large.sum())} à plus de 1 m³/s")

# BIAIS MENSUEL dans le protocole de REFERENCE. Le score seul ne dit pas OU le modele
# se trompe, et les rapports mensuels vivaient jusqu'ici dans des scripts de diagnostic
# qui ne reproduisaient pas le pilote. Fevrier est le plus gros ecart connu du champion
# (0.688 de l'observe, quand Hydrotel fait l'erreur inverse a 1.235).
import pandas as _pdm
_mo = _pdm.DatetimeIndex(times[np.flatnonzero(sl)[0]:np.flatnonzero(sl)[-1] + 1]).month
_qs_np = Qs.numpy(); _qo_np = qo_test.numpy()
_rap = []
for _m in range(1, 13):
    _k = _mo == _m
    if _k.sum() < 10:
        _rap.append(float("nan")); continue
    # Memes jours des deux cotes : la simulation comptait aussi les jours sans mesure, ce qui gonflait le rapport (avril 1,5 au lieu de 1,26, 2026-12-03).
    _num = np.nansum(np.where(np.isfinite(_qo_np[_k]), _qs_np[_k], np.nan), 0); _den = np.clip(np.nansum(_qo_np[_k], 0), 1e-9, None)
    _rap.append(float(np.nanmedian(_num / _den)))
# ── AUDIT DE FERMETURE DU BILAN D'EAU (ETL_BILAN=1) ──────────────────────────
# Le depot teste la conservation de masse du ROUTAGE mais PAS celle de la colonne
# verticale. Or le deficit de debit est de -6.5 % par an, dont 86 % en avril, et les
# ecarts mensuels NE SE COMPENSENT PAS : il faut chercher une PERTE. Regle de decision
# ecrite AVANT la mesure : erreur < 0.1 % de la precipitation = ferme (bruit numerique),
# > 1 % = fuite reelle, entre les deux = suspect. Dette #42 du registre.
if os.environ.get("ETL_BILAN", "0") == "1":
    if not _WANTS_DIAGNOSTICS:
        print("[etl] bilan : ETL_BILAN=1 exige ETL_CMP_NEIGE=1 (diagnostics requis)")
    else:
        _st = model.vertical_column._static["soil"]
        def _mmv(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        _z1, _z2, _z3 = _mmv(_st["z1"]), _mmv(_st["z2"]), _mmv(_st["z3"])
        _P_tot = FORCING[:, :, 0].cpu().numpy()
        _etr = _DIAG.etr.cpu().numpy()
        _lat = _DIAG.lateral_mm.cpu().numpy()
        from meandre.vertical.hydrotel_column import SOIL_FRACTION_FLOOR
        _fsa = np.clip(_mmv(_st["fsa"]), SOIL_FRACTION_FLOOR, None)
        # Termes du bilan, en hauteur sur l'aire du troncon : l'eau du sol (teneurs par unite de surface de sol) est multipliee par la fraction de sol fsa, et les flux du premier jour, dont la variation de stock n'est pas enregistree, sont exclus (meandre/run/water_balance.py, 2026-12-01). Le milieu humide entre par wet_vol et etr_mh (2026-08-20), la sublimation et le prelevement souterrain net (R527) comme sorties.
        from meandre.run.water_balance import column_water_balance
        _terms = column_water_balance(_DIAG, _st, _P_tot)
        _ent, _evmh, _gwp, _dS, _err = _terms["precipitation"], _terms["evap. milieu humide"], _terms["prelevement nappe"], _terms["variation de stock"], _terms["erreur"]
        _rel = _err / np.clip(_ent, 1e-9, None)
        print("[etl] BILAN D'EAU de la colonne, cumul sur toute la simulation (mm) :")
        print(f"        precipitation      {np.nanmean(_ent):10.0f}")
        print(f"        ETR                {np.nanmean(_terms['ETR']):10.0f}")
        print(f"        production         {np.nanmean(_terms['production']):10.0f}")
        print(f"        evap. milieu humide{np.nanmean(_evmh):10.0f}")
        print(f"        prelevement nappe  {np.nanmean(_gwp):10.0f}")
        print(f"        variation de stock {np.nanmean(_dS):10.0f}")
        print(f"        ERREUR             {np.nanmean(_err):10.0f}  "
              f"({100*np.nanmean(_rel):+.2f} % de la precipitation)")
        print(f"        par noeud : q10 {100*np.nanpercentile(_rel,10):+.2f} % | "
              f"med {100*np.nanmedian(_rel):+.2f} % | q90 {100*np.nanpercentile(_rel,90):+.2f} %")
        # Troncons dont l'erreur est la plus forte en valeur absolue : indice local, erreur (mm et %), fraction de sol, termes principaux.
        _worst = np.argsort(-np.abs(np.nan_to_num(_err)))[:10]
        print("        troncons de plus forte erreur (indice : mm, % de la pluie, fsa, ETR, production, variation de stock) : " + " ; ".join(f"{int(i)} : {_err[i]:+.0f}, {100*_rel[i]:+.2f} %, {_fsa[i]:.2f}, {_terms['ETR'][i]:.0f}, {_terms['production'][i]:.0f}, {_dS[i]:+.0f}" for i in _worst))
        # BILAN MENSUEL (2026-10-08) : ou va la pluie de chaque mois, moyenne du domaine, en
        # mm par mois et par an. Pose pour la Monteregie : l'ete simule a moitie vide avec un
        # volume annuel juste, il faut savoir quel reservoir retient l'eau de juillet (R329).
        import pandas as _pdb2
        _month_B = _pdb2.DatetimeIndex(times).month.to_numpy()
        _anB = _pdb2.DatetimeIndex(times).year.to_numpy()
        _swe_b = _DIAG.swe.cpu().numpy()
        _soil_b = 1000.0 * _fsa * (_DIAG.theta1.cpu().numpy() * _z1 + _DIAG.theta2.cpu().numpy() * _z2 + _DIAG.theta3.cpu().numpy() * _z3)
        _gw_b = _DIAG.s_gw.cpu().numpy()
        def _dmonth(x):
            d = np.diff(x, axis=0, prepend=x[0:1])
            return d
        _dsw, _dso, _dgw = _dmonth(_swe_b), _dmonth(_soil_b), _dmonth(_gw_b)
        print("[etl] BILAN MENSUEL de la colonne, moyenne du domaine, mm par mois (moyenne des annees) :")
        print("        mois   pluie    ETR   prod.   dNeige   dSol  dNappe")
        for _m in range(1, 13):
            _sel = _month_B == _m
            _na = len(np.unique(_anB[_sel]))
            if _na == 0:
                continue
            _f = lambda a: float(np.nanmean(a[_sel].sum(axis=0))) / _na
            print(f"        {_m:4d} {_f(_P_tot):7.0f} {_f(_etr):6.0f} {_f(_lat):7.0f} {_f(_dsw):8.0f} {_f(_dso):6.0f} {_f(_dgw):7.0f}")
        # ETR PAR COUCHE et teneur en eau relative (2026-10-08) : d'ou l'evaporation d'ete tire-t-elle
        # son eau, et la zone racinaire est-elle jamais limitee ? theta rapporte a la porosite, et
        # position entre point de fletrissement (0) et capacite au champ (1).
        _e123 = [getattr(_DIAG, f"etr{i}", None) for i in (1, 2, 3)]
        if all(e is not None for e in _e123):
            _e123 = [e.cpu().numpy() for e in _e123]
            _th = [_DIAG.theta1.cpu().numpy(), _DIAG.theta2.cpu().numpy(), _DIAG.theta3.cpu().numpy()]
            def _stv(k, default=None):
                v = _st.get(k)
                return _mmv(v) if v is not None else default
            print("[etl] ETR PAR COUCHE (mm/mois) et teneur relative (theta/porosite ; (theta-pf)/(cc-pf)), juin a septembre :")
            print("        mois  ETR1  ETR2  ETR3 | th1/por th2/por th3/por | dispo1 dispo2 dispo3")
            for _m in (5, 6, 7, 8, 9):
                _sel = _month_B == _m
                _na = len(np.unique(_anB[_sel]))
                if _na == 0:
                    continue
                _e = [float(np.nanmean(e[_sel].sum(axis=0))) / _na for e in _e123]
                _r, _d = [], []
                for i in (1, 2, 3):
                    _por = _stv(f"thetas{i}")
                    _cc, _pf = _stv(f"thetacc{i}" if i > 1 else "thetacc"), _stv(f"thetapf{i}" if i > 1 else "thetapf")
                    _t = _th[i - 1][_sel].mean(axis=0)
                    _r.append(float(np.nanmean(_t / _por)) if _por is not None else np.nan)
                    _d.append(float(np.nanmean((_t - _pf) / np.clip(_cc - _pf, 1e-6, None))) if (_cc is not None and _pf is not None) else np.nan)
                print(f"        {_m:4d} {_e[0]:5.0f} {_e[1]:5.0f} {_e[2]:5.0f} | {_r[0]:7.2f} {_r[1]:7.2f} {_r[2]:7.2f} | {_d[0]:6.2f} {_d[1]:6.2f} {_d[2]:6.2f}")
        # DEMANDE ET PARTAGE DE LA PRODUCTION (2026-10-08) : ETP de la formule en vigueur, et
        # production de surface, hypodermique et de base, par mois. Dit si la demande d'ete
        # est trop haute et d'ou vient (ou ne vient pas) l'eau des averses (R340).
        _etp_d = getattr(_DIAG, "etp", None)
        _ps, _ph, _pb = (getattr(_DIAG, k, None) for k in ("prod_surf", "prod_hypo", "prod_base"))
        if _etp_d is not None and _ps is not None:
            _etp_d, _ps, _ph, _pb = (x.cpu().numpy() for x in (_etp_d, _ps, _ph, _pb))
            print("[etl] DEMANDE ET PRODUCTION PAR MOIS (mm/mois, moyenne du domaine) :")
            # ETP : demande par unite de surface au K_c du jour (phenologie des feuillus). Dem. tr. : demande du troncon entier, classes sans
            # phenologie au K_c de base et eau libre a la demande de reference comprises, meme perimetre que l'ETR (sol, interception, eau libre).
            _dem = getattr(_DIAG, "etp_reach", None)
            _dem = _dem.cpu().numpy() if _dem is not None else None
            print("        mois    ETP    ETR  ETR/ETP  dem.tr ETR/dem | surf  hypo  base")
            for _m in range(1, 13):
                _sel = _month_B == _m
                _na = len(np.unique(_anB[_sel]))
                if _na == 0:
                    continue
                _g = lambda a: float(np.nanmean(a[_sel].sum(axis=0))) / _na
                _p, _e = _g(_etp_d), _g(_etr)
                _dr = _g(_dem) if _dem is not None else float("nan")
                print(f"        {_m:4d} {_p:6.0f} {_e:6.0f} {_e / max(_p, 1e-6):8.2f} {_dr:7.0f} {_e / max(_dr, 1e-6):7.2f} | {_g(_ps):4.0f} {_g(_ph):5.0f} {_g(_pb):5.0f}")
        _abs = abs(float(np.nanmean(_rel)))
        # LA FUITE SUIT-ELLE LES FRACTIONS D'OCCUPATION ? Prediction : prod_surf pondere
        # lruis par fsa, leau par fse (eau libre) et lprec par fsi (impermeable), avec
        # leau = clamp(apport - etp, 0). L'ETR declaree au bilan est celle du noeud
        # ENTIER. Si les fractions ne somment pas a 1, ou si le plancher mord sur l'eau
        # libre, de l'eau se cree ou disparait. La fuite devrait alors suivre f_water
        # et f_urban.
        try:
            import pandas as _pdb
            _rwb = _pdb.read_parquet(f"{_paths.DATA_ROOT}/quebec/territorial-raw-QC.parquet")
            _rwb = _rwb[_rwb.region == REG]
            if len(_rwb) == len(_rel):
                for _col in ("f_water", "f_urban", "f_wetland", "f_forest"):
                    _x = _rwb[_col].values
                    _ok = np.isfinite(_x) & np.isfinite(_rel)
                    _c = float(np.corrcoef(_x[_ok], _rel[_ok])[0, 1])
                    print(f"        correlation fuite / {_col:10s} : {_c:+.3f}")
                _q = _pdb.qcut(_rwb["f_water"].values, 4, duplicates="drop")
                print(f"        fuite par quartile de f_water :")
                for _b in sorted(set(_q)):
                    _k = (_q == _b)
                    print(f"          {str(_b):>18s} n={_k.sum():5d} "
                          f"{100*np.nanmean(_rel[_k]):+6.2f} %")
            else:
                print(f"        (fractions indisponibles : {len(_rwb)} vs {len(_rel)} noeuds)")
        except Exception as _eb:
            print(f"        (correlation impossible : {type(_eb).__name__}: {_eb})")
        _verdict = ("FERME (bruit numerique)" if _abs < 0.001 else
                    "FUITE REELLE" if _abs > 0.01 else "SUSPECT")
        print(f"        VERDICT : {_verdict}  (regle posee avant la mesure : "
              f"<0.1 % ferme, >1 % fuite)")

# ── CYCLE SAISONNIER DES STOCKS (ETL_STOCKS=1) ───────────────────────────────
# L'audit ci-dessus ferme le bilan sur le CUMUL : rien ne se perd sur la duree de la
# simulation. Il ne dit pas OU l'eau attend entre-temps. Or le defaut du champion est
# un DEPLACEMENT dans l'annee (avril a 0.729, decembre a 1.207) alors que le printemps
# n'est pas limite par l'apport : l'ecoulement d'avril-mai vaut 0.31 a 0.45 de la neige
# plus la pluie (R20). Le modele ne RETIENT donc pas en debut d'hiver ce qu'il devrait
# relacher au printemps ; reste a savoir lequel de ses reservoirs se vide. On sort la
# climatologie mensuelle de chaque stock et de chaque flux, en mm, moyennee sur les
# noeuds -- une question de FORME, sans echelle, donc lisible malgre R19 (de decembre a
# mars la cible observee est une interpolation a la main, pas une mesure).
if os.environ.get("ETL_STOCKS", "0") == "1":
    if not _WANTS_DIAGNOSTICS:
        print("[etl] stocks : ETL_STOCKS=1 exige ETL_CMP_NEIGE=1 (diagnostics requis)")
    else:
        _sts = model.vertical_column._static["soil"]
        def _np1(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        _sz1, _sz2, _sz3 = _np1(_sts["z1"]), _np1(_sts["z2"]), _np1(_sts["z3"])
        _month_tot = _pdm.DatetimeIndex(times).month.to_numpy()
        _storages = {
            "manteau": _DIAG.swe.cpu().numpy(),
            "canopee": _DIAG.canopy.cpu().numpy(),
            "sol L1": 1000.0 * _DIAG.theta1.cpu().numpy() * _sz1,
            "sol L2": 1000.0 * _DIAG.theta2.cpu().numpy() * _sz2,
            "sol L3": 1000.0 * _DIAG.theta3.cpu().numpy() * _sz3,
            "milieu humide": (_DIAG.wet_vol.cpu().numpy()
                              if _DIAG.wet_vol is not None else None),
            "nappe": _DIAG.s_gw.cpu().numpy(),
        }
        _storages = {k: v for k, v in _storages.items() if v is not None}
        _flux = {
            "precipitation": FORCING[:, :, 0].cpu().numpy(),
            "apport au sol": _DIAG.snowmelt.cpu().numpy(),   # MAL NOMME : apport total
            "ETR": _DIAG.etr.cpu().numpy(),
            "production": _DIAG.lateral_mm.cpu().numpy(),
        }
        # PARTITION DE LA PRODUCTION (2026-08-21). La couche profonde n'a qu'UN exutoire
        # dans bv3c2 : `q3 = krec * z3 * theta3`, qui alimente directement prod_base. Avec
        # le krec uniforme du pilote (5e-5 m/h), z3 = 2.65 m et theta a saturation 0.433,
        # ce debit plafonne a 1.38 mm/j, soit ~503 mm/an -- du meme ordre que la production
        # TOTALE (549 mm/an). Deux lectures opposees en decoulent : ou bien L3 est un tuyau
        # sature qui ne stocke rien, ou bien elle travaille a pleine capacite et porte
        # l'essentiel de l'ecoulement. La partition tranche, le calcul ne le peut pas.
        for _key, _name in (("prod_surf", "  dont surface"), ("prod_hypo", "  dont hypoderm."),
                           ("prod_base", "  dont base")):
            _v = getattr(_DIAG, _key, None)
            if _v is not None:
                _flux[_name] = _v.cpu().numpy()
        if _DIAG.etr_mh is not None:
            _flux["evap. milieu humide"] = _DIAG.etr_mh.cpu().numpy()
        _n = len(_month_tot)
        print("\n[etl] STOCKS, niveau moyen par mois (mm sur le bassin, moyenne des noeuds) :")
        print("        " + f"{'stock':>16s}" + "".join(f"{_m:>7d}" for _m in range(1, 13)))
        _cyc = {}
        for _name, _v in _storages.items():
            _c = np.array([np.nanmean(_v[:_n][_month_tot == _m]) for _m in range(1, 13)])
            _cyc[_name] = _c
            print("        " + f"{_name:>16s}" + "".join(f"{_x:7.0f}" for _x in _c))
        _tot = np.sum(list(_cyc.values()), axis=0)
        print("        " + f"{'TOTAL':>16s}" + "".join(f"{_x:7.0f}" for _x in _tot))
        print("\n[etl] FLUX, lame moyenne par mois (mm/mois, moyenne des noeuds) :")
        print("        " + f"{'flux':>16s}" + "".join(f"{_m:>7d}" for _m in range(1, 13)))
        for _name, _v in _flux.items():
            _c = np.array([np.nansum(_v[:_n][_month_tot == _m])
                           / max((_month_tot == _m).sum(), 1) * 30.4
                           / max(_v.shape[1], 1) for _m in range(1, 13)])
            print("        " + f"{_name:>16s}" + "".join(f"{_x:7.1f}" for _x in _c))
        print("\n[etl] VARIATION decembre -> avril, par stock (mm ; negatif = le")
        print("      reservoir se VIDE pendant l'hiver au lieu de se remplir) :")
        for _name, _c in sorted(_cyc.items(), key=lambda kv: kv[1][3] - kv[1][11]):
            print(f"        {_name:>16s} : dec {_c[11]:8.0f} -> avr {_c[3]:8.0f}"
                  f"   {_c[3]-_c[11]:+8.0f}")
        print(f"        {'TOTAL':>16s} : dec {_tot[11]:8.0f} -> avr {_tot[3]:8.0f}"
              f"   {_tot[3]-_tot[11]:+8.0f}")

# ── AUDIT DES CONTRAINTES AUXILIAIRES (ETL_AUX=1) ────────────────────────────
# Motif (R23, 2026-08-21) : GRACE etait branche depuis toujours (w_tws=0.2 dans la
# config de base) et ne contraignait RIEN, parce que la perte juge des mois INDIVIDUELS
# a sigma=25 mm -- l'incertitude d'UNE observation -- alors que l'erreur est un biais
# saisonnier SYSTEMATIQUE moyenne sur vingt ans. Lu a la bonne echelle de bruit, le
# meme residu passe de 1.05 a 4.8 ecarts-types. Avant de toucher a quoi que ce soit, on
# pose la MEME question aux trois auxiliaires : quelle part du residu est un biais
# saisonnier repetable, et la perte le voit-elle ?
#
# Decomposition, pour chaque auxiliaire : residu quotidien moyen-bassin r(t), sa
# CLIMATOLOGIE mensuelle (partie systematique, celle qui ne s'efface pas en moyennant
# les annees) et la dispersion interannuelle autour d'elle (le bruit). La significativite
# du biais est systematique / (dispersion / sqrt(n_annees)). Un auxiliaire dont le biais
# est significatif mais dont la perte est deja satisfaite est une contrainte gaspillee.
if os.environ.get("ETL_AUX", "0") == "1":
    if not _WANTS_DIAGNOSTICS:
        print("[etl] aux : ETL_AUX=1 exige ETL_CMP_NEIGE=1 (diagnostics requis)")
    else:
        _idx = _pdm.DatetimeIndex(times)
        _year_t, _mo_t = _idx.year.to_numpy(), _idx.month.to_numpy()

        def _audit(field_name, sim, obs, unit, weight, sigma_loss, note=""):
            """sim, obs : (T,) moyenne-bassin alignees sur `times`, NaN admis."""
            _v = np.isfinite(sim) & np.isfinite(obs)
            if _v.sum() < 200:
                print(f"\n  {field_name} : indisponible ({int(_v.sum())} pas valides)"); return
            _r = np.where(_v, sim - obs, np.nan)
            # climatologie mensuelle du residu = partie SYSTEMATIQUE
            _sys = np.array([np.nanmean(_r[_mo_t == _m]) for _m in range(1, 13)])
            # dispersion interannuelle autour de cette climatologie = BRUIT
            _mean_am, _nan = [], []
            for _m in range(1, 13):
                _va = [np.nanmean(_r[(_mo_t == _m) & (_year_t == _a)])
                       for _a in np.unique(_year_t)]
                _va = np.array([x for x in _va if np.isfinite(x)])
                _mean_am.append(_va.std() if len(_va) > 2 else np.nan)
                _nan.append(len(_va))
            _disp, _nann = np.array(_mean_am), np.array(_nan, float)
            _rms_sys = float(np.sqrt(np.nanmean(_sys ** 2)))
            _rms_tot = float(np.sqrt(np.nanmean(_r ** 2)))
            _sig_clim = _disp / np.sqrt(np.clip(_nann, 1, None))
            _z = np.abs(_sys) / np.clip(_sig_clim, 1e-9, None)
            print(f"\n  ── {field_name} ({unit}) | poids actif {weight}"
                  + (f" | sigma de la perte {sigma_loss}" if sigma_loss else " | MSE brute, sans sigma")
                  + (f"\n     {note}" if note else ""))
            print("       mois " + "".join(f"{_m:>7d}" for _m in range(1, 13)))
            print("     biais  " + "".join(f"{_x:7.2f}" for _x in _sys))
            print("     ecart-t" + "".join(f"{_x:7.1f}" for _x in _z))
            print(f"     residu total {_rms_tot:.3f} | part SYSTEMATIQUE {_rms_sys:.3f} "
                  f"({100*_rms_sys/max(_rms_tot,1e-9):.0f} %) | reste = bruit")
            print(f"     biais saisonnier a {np.nanmax(_z):.1f} ecarts-types au pire mois "
                  f"(mois {int(np.nanargmax(_z))+1})")
            if sigma_loss:
                _read = _rms_tot / float(sigma_loss)
                print(f"     LA PERTE LIT : {_read:.2f} ecart-type"
                      + ("  -> DEJA SATISFAITE, ne pousse plus" if _read < 1.5 else ""))

        # DEMANDE OU OFFRE ? (remarque d'Essi, 2026-08-21). Un residu d'ET ne dit pas
        # a lui seul d'ou il vient : la phenologie et la formule d'ETP fixent la DEMANDE,
        # l'humidite du sol fixe l'OFFRE, et le forcage porte les deux. Le rapport
        # ETR/ETP tranche : proche de 1, l'evaporation est bornee par la demande et le
        # sol ne joue pas ; nettement sous 1, c'est le sol qui retient. On imprime aussi
        # la saturation par couche, parce qu'un sol qui ne descend jamais sous ~0.9 de
        # sa porosite ne peut pas etre limitant, quel que soit le rapport.
        _etr_m = _DIAG.etr.cpu().numpy()
        _etp_m = _DIAG.etp.cpu().numpy() if _DIAG.etp is not None else None
        _sat = model.vertical_column._static["soil"]
        def _n3(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        print("\n[etl] DEMANDE OU OFFRE : rapport ETR/ETP et saturation du sol, par mois")
        print("      (ETR/ETP proche de 1 = borne par la DEMANDE, le sol ne retient pas ;")
        print("       saturation = theta / porosite, un sol au-dessus de ~0.9 n'est jamais limitant)")
        _por = _n3(model.spatial_encoder(td.node_coords, td.territorial.to_tensor()).porosity_1) \
            if hasattr(model, "spatial_encoder") else None
        print("        " + f"{'':>14s}" + "".join(f"{_m:>7d}" for _m in range(1, 13)))
        if _etp_m is not None:
            _r = [np.nansum(_etr_m[_mo_t == _m]) / max(np.nansum(_etp_m[_mo_t == _m]), 1e-9)
                  for _m in range(1, 13)]
            print("        " + f"{'ETR/ETP':>14s}" + "".join(f"{_x:7.2f}" for _x in _r))
        for _name, _th, _zz in (("sat. L1", _DIAG.theta1, "1"), ("sat. L2", _DIAG.theta2, "2"),
                               ("sat. L3", _DIAG.theta3, "3")):
            _t = _th.cpu().numpy()
            _p = _n3(getattr(model.spatial_encoder(td.node_coords, td.territorial.to_tensor()),
                             f"porosity_{_zz}"))
            _s2 = _t / np.clip(_p, 1e-9, None)
            print("        " + f"{_name:>14s}"
                  + "".join(f"{np.nanmean(_s2[_mo_t == _m]):7.2f}" for _m in range(1, 13)))
            # UNE MOYENNE ARRONDIE A 1.00 NE DIT PAS SI LE SOL EST *EPINGLE* A SATURATION.
            # La difference compte : un reservoir a 0.95 respire encore un peu, un
            # reservoir epingle a la porosite est un tuyau et n'a aucune capacite. On
            # imprime donc la valeur absolue et la part des cas colles a la borne.
            print("        " + f"{'':>14s}   theta med {np.nanmedian(_t):.4f} | "
                  f"porosite med {np.nanmedian(_p):.4f} | "
                  f"epingle (>=0.999) {100*np.nanmean(_s2 >= 0.999):.1f} % "
                  f"des couples noeud-jour")

        print("\n[etl] AUDIT DES CONTRAINTES AUXILIAIRES")
        print("      biais = climatologie mensuelle du residu simule-observe (partie qui")
        print("      ne s'efface PAS en moyennant les annees) ; ecart-t = sa significativite")
        print("      contre la dispersion interannuelle, dispersion/sqrt(n annees).")
        # ET : MOD16, moyenne 8 jours des deux cotes (meme appariement que la perte)
        # MOYENNE-BASSIN QUI IGNORE LES MANQUANTS. `.mean(dim=1)` propage : MODIS a des
        # trous PAR NOEUD, donc un seul noeud absent suffit a rendre NaN la moyenne du
        # jour entier, et l'audit lisait 0 pas valide sur 9000.
        def _basin_mean(x):
            a = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
            return np.nanmean(np.where(np.isfinite(a), a, np.nan), axis=1)

        def _calibrated(series_t0):
            """place une serie qui demarre a t0 sur l'axe complet `times`."""
            out = np.full(len(times), np.nan)
            out[t0:t0 + len(series_t0)] = series_t0
            return out

        _eo = getattr(td, "et_obs", None)
        if _eo is not None:
            _audit("MODIS ET (MOD16)", _basin_mean(_DIAG.etr), _calibrated(_basin_mean(_eo)),
                   "mm/j", lcfg.get("w_et", 0.0), None,
                   "w_et=0 dans la recette du champion : contrainte DEBRANCHEE")
        else:
            print("\n  MODIS ET : non charge")
        # Neige : fraction de couverture, meme transformation que la perte.
        # LU DIRECTEMENT EN BASE : `with_forcing` (l.152) reconstruit TrainingData sans
        # recopier `swe_obs`, donc td.swe_obs est None dans tout le pilote quebecois et
        # `_need_snow` du trainer est toujours faux. On mesure la contrainte telle
        # qu'elle SERAIT, sans rien changer au comportement d'entrainement.
        _so = getattr(td, "swe_obs", None)
        if _so is None:
            try:
                from meandre.data.basin_cache import BasinCache as _BC
                _so = _BC(_paths.data_path("quebec", f"{REG}.duckdb")).load_modis_snow(
                    times[0], times[-1], device="cpu")
                if _so is not None:
                    print("\n  (neige relue en base : td.swe_obs est None, voir with_forcing l.152)")
            except Exception as _es_:
                print(f"\n  MODIS neige : relecture impossible ({type(_es_).__name__}: {_es_})")
                _so = None
        if _so is not None:
            _ss = _basin_mean(1.0 - torch.exp(-_DIAG.swe / 15.0))
            _sb = _basin_mean(_so)
            _audit("MODIS couverture nivale", _ss,
                   _sb if len(_sb) == len(_ss) else _calibrated(_sb),
                   "fraction 0-1", lcfg.get("w_snow", 0.0), None,
                   "JAMAIS ACTIVE : with_forcing perd swe_obs, donc _need_snow est faux")
        else:
            print("\n  MODIS neige : non charge")
        # GRACE : deja etabli par R23, on le repasse au meme moule pour comparaison
        _to = getattr(td, "tws_obs", None)
        if _to is not None:
            _sts2 = model.vertical_column._static["soil"]
            def _n2(x):
                return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
            _stw = (_DIAG.swe.cpu().numpy() + _DIAG.canopy.cpu().numpy()
                    + 1000.0 * (_DIAG.theta1.cpu().numpy() * _n2(_sts2["z1"])
                                + _DIAG.theta2.cpu().numpy() * _n2(_sts2["z2"])
                                + _DIAG.theta3.cpu().numpy() * _n2(_sts2["z3"]))
                    + (_DIAG.wet_vol.cpu().numpy() if _DIAG.wet_vol is not None else 0.0)
                    + _DIAG.s_gw.cpu().numpy()).mean(axis=1)
            _tob = np.full_like(_stw, np.nan)
            _tmp = _to.cpu().numpy()
            _tob[t0:t0 + len(_tmp)] = _tmp
            # centrage long terme des DEUX cotes, comme tws_anomaly_loss
            _vv = np.isfinite(_stw) & np.isfinite(_tob)
            _audit("GRACE TWS", _stw - np.nanmean(_stw[_vv]), _tob - np.nanmean(_tob[_vv]),
                   "mm", lcfg.get("w_tws", 0.0), 25.0,
                   "R23 : sigma=25 est l'incertitude d'UN mois, pas de la climatologie")
        else:
            print("\n  GRACE : non charge")

# ECART EN VOLUME, mois par mois. Un RAPPORT ne dit rien du volume qu'il represente :
# 27 % du volume d'avril, mois de crue, pese bien plus que 20 % de celui de decembre.
# Sans cette table on croit voir un deplacement d'eau la ou il y a une perte nette
# (confusion commise le 2026-08-20 : "il relache l'eau d'avril en decembre").
_vol_o = np.zeros(12); _vol_s = np.zeros(12)
for _m in range(1, 13):
    _k = _mo == _m
    if _k.sum() < 10:
        continue
    # Simule et observe sur les MEMES jours mesures (2026-11-08) : sans ce masque, les debits reconstitues retires
    # (stations.exclude_reconstructed) laissaient le simule compte sur tout l'hiver, d'ou des rapports de 50 a 90.
    _ok = np.isfinite(_qo_np[_k])
    _vo = np.nansum(np.where(_ok, _qo_np[_k], np.nan)); _vs = np.nansum(np.where(_ok, _qs_np[_k], np.nan))
    _vol_o[_m - 1], _vol_s[_m - 1] = _vo, _vs
_tot_o = _vol_o.sum()
print("[etl] ecart en VOLUME par mois (somme sur stations et annees, m3/s-jours) :")
print(f"        {'mois':>5s} {'observe':>10s} {'simule':>10s} {'ecart':>10s} {'% du total annuel':>18s}")
for _m in range(12):
    if _vol_o[_m] == 0:
        continue
    _e = _vol_s[_m] - _vol_o[_m]
    print(f"        {_m+1:5d} {_vol_o[_m]:10.0f} {_vol_s[_m]:10.0f} {_e:+10.0f} "
          f"{100*_e/max(_tot_o,1e-9):17.1f} %")
_en = _vol_s.sum() - _tot_o
print(f"        {'ANNEE':>5s} {_tot_o:10.0f} {_vol_s.sum():10.0f} {_en:+10.0f} "
      f"{100*_en/max(_tot_o,1e-9):17.1f} %")
print("[etl] lecture : si les ecarts mensuels se COMPENSENT (total ~0), l'eau est")
print("      deplacee dans le temps. S'ils s'additionnent, il en manque vraiment.")
print("[etl] simule/observe par mois : " + " ".join(
    f"{_m:02d}={_r:.3f}" for _m, _r in zip(range(1, 13), _rap)))

# DECOMPOSITION du KGE : correlation, biais de volume, rapport de variabilite.
# Un score agrege ne dit pas OU l'on perd. Ajoute le 2026-08-20 : le biais mensuel a
# montre que nous et Hydrotel nous trompons en sens OPPOSES tout en etant separes de
# 0.042, donc l'ecart n'est pas dans le volume mensuel mais ailleurs.
def _components(_o, _s):
    _r, _b, _g = [], [], []
    for _k in range(_s.shape[1]):
        _v = np.isfinite(_o[:, _k]) & np.isfinite(_s[:, _k])
        if _v.sum() < 60: continue
        _oo, _ss = _o[_v, _k], _s[_v, _k]
        if _oo.std() < 1e-9 or _ss.std() < 1e-9 or _oo.mean() <= 0 or _ss.mean() <= 0: continue
        _r.append(np.corrcoef(_oo, _ss)[0, 1])
        _b.append(_ss.mean() / _oo.mean())
        _g.append((_ss.std() / _ss.mean()) / (_oo.std() / _oo.mean()))
    return np.median(_r), np.median(_b), np.median(_g)
_cr, _cb, _cg = _components(_qo_np, _qs_np)
print(f"[etl] composantes medianes : r={_cr:.4f} beta={_cb:.4f} gamma={_cg:.4f}")

# ── NEIGE MESUREE : le manteau simule contre les releves CanSWE ──────────────
# Question tranchee ici : la crue printaniere arrive avec un mois de retard (avril
# 0.729, mai 1.07-1.42). Est-ce que le manteau FOND TROP TARD, ou n'a-t-il jamais eu
# la BONNE MASSE ? Le debit ne peut pas repondre, il est deja la variable ajustee.
# CanSWE est une MESURE : aucune circularite. Contrainte de TENDANCE et de TIMING,
# jamais de NIVEAU (un site est souvent en clairiere, le troncon porte sa foret).
# Sans le manteau parmi les diagnostics gardes (`diagnostics.kept`), la comparaison est sautee.
if _WANTS_DIAGNOSTICS and _DIAG.swe is not None:
    from meandre.data.basin_cache import BasinCache as _BC
    from meandre.run.territory_data import _paths as _jp
    _db = _jp(REG)[0]
    _measured, _sit = _BC(_db).load_canswe(_HO[0].strip(), _HO[1].strip())
    if _measured is None or _measured.empty:
        print("[etl] neige : aucune mesure CanSWE dans la fenetre")
    else:
        _swe = _DIAG.swe.cpu().numpy()                      # (T, n_noeuds), mm
        _tt = _pdm.DatetimeIndex(times)
        _pos = {d: k for k, d in enumerate(_tt.normalize())}
        _m = _measured.copy()
        _m["t"] = _m["date"].map(lambda x: _pos.get(_pdm.Timestamp(x).normalize()))
        _m = _m[_m["t"].notna()]
        _m["t"] = _m["t"].astype(int)
        _m["sim"] = _swe[_m["t"].values, _m["node_idx"].values]
        _m = _m[np.isfinite(_m["sim"]) & np.isfinite(_m["swe_mm"])]
        print(f"[etl] neige : {len(_m):,} couples simule/mesure sur "
              f"{_m.swe_station_id.nunique()} sites")
        _m["mois"] = _pdm.DatetimeIndex(_m["date"]).month
        print("[etl] neige, simule/mesure par mois :", " ".join(
            f"{_mo:02d}={_g.sim.sum()/max(_g.swe_mm.sum(), 1e-9):.2f}"
            for _mo, _g in _m.groupby("mois") if len(_g) >= 20))
        # MASSE : rapport des pics annuels. TIMING : date de disparition (< 10 mm).
        _m["an"] = _pdm.DatetimeIndex(_m["date"]).year
        print(f"{'annee':>6s} {'pic mes':>8s} {'pic sim':>8s} {'ratio':>6s} "
              f"{'dispar. mes':>12s} {'dispar. sim':>12s} {'ecart':>6s}")
        for _an, _g in _m.groupby("an"):
            _j = _pdm.DatetimeIndex(_g["date"]).dayofyear
            # PIC : mediane des pics PAR SITE, et non maximum global. Comparer deux
            # maxima revient a comparer des sites et des jours differents ; la premiere
            # version de ce bloc le faisait (2026-08-20), et une variante encore pire
            # comparait un maximum de site a une precipitation MOYENNE de domaine, ce
            # qui suggerait a tort un forcage insuffisant.
            _pp = _g.groupby("swe_station_id").agg(mes=("swe_mm", "max"), sim=("sim", "max"))
            _pp = _pp[(_pp.mes > 0) & (_pp.sim >= 0)]
            _pm, _ps = float(_pp.mes.median()), float(_pp.sim.median())
            _hiv = _g[(_j >= 60) & (_j <= 180)]
            if _hiv.empty:
                continue
            _jm = _pdm.DatetimeIndex(_hiv["date"]).dayofyear
            _vm = _hiv.groupby(_jm)["swe_mm"].mean()
            _vs = _hiv.groupby(_jm)["sim"].mean()
            def _end(series):
                _after = series[series.index >= series.idxmax()]
                _below = _after[_after < 10.0]
                return int(_below.index[0]) if len(_below) else -1
            _dm, _ds = _end(_vm), _end(_vs)
            print(f"{_an:6d} {_pm:8.0f} {_ps:8.0f} {_ps/max(_pm,1e-9):6.2f} "
                  f"{_dm:12d} {_ds:12d} {_ds-_dm if _dm>0 and _ds>0 else 0:+6d}")
        print("[etl] lecture : ratio de pic < 1 = masse manquante ; ecart de "
              "disparition > 0 = fonte TARDIVE (en jours juliens)")
        # NOS PERTES HIVERNALES SONT-ELLES EXCESSIVES ? Reference MESUREE sur CanSWE
        # seul : un manteau REEL perd 24.6 % de ce qu'il accumule entre decembre et
        # fevrier (15 719 intervalles d'OUTV). On imprime ici la meme quantite pour le
        # modele. Sans cette reference, "notre manteau est trop leger" ne se juge pas.
        # On somme les BAISSES de SWE, exactement comme la reference CanSWE, et sur la
        # MEME fenetre que le reste de l'evaluation. Ne PAS utiliser _DIAG.snowmelt :
        # ce champ est mal nomme, il contient l'apport TOTAL au sol (donc la pluie hors
        # saison nivale), et le lire comme une fonte donnait 1741 % du pic.
        # APPARIEMENT STRICT : on differencie le simule AUX MEMES DATES que les releves,
        # site par site, exactement comme la mesure. Differencier la serie quotidienne
        # complete donnait 46.7 % contre 24.6 % mesures, mais un echantillonnage plus
        # fin capte plus d'oscillations : le confondant valait a lui seul un facteur
        # proche de 2. Ici il est elimine, il ne reste que point contre moyenne de
        # troncon (2026-08-20).
        _gs = _ps = _gm = _pm2 = 0.0
        _nint = 0
        for _sid, _g in _m.sort_values("date").groupby("swe_station_id"):
            _dt = _pdm.DatetimeIndex(_g["date"])
            _vs, _vm = _g["sim"].values, _g["swe_mm"].values
            for _k in range(1, len(_g)):
                _nj = (_dt[_k] - _dt[_k - 1]).days
                if not (1 <= _nj <= 31) or _dt[_k].month not in (12, 1, 2):
                    continue
                _ds, _dm = float(_vs[_k] - _vs[_k - 1]), float(_vm[_k] - _vm[_k - 1])
                _gs += max(_ds, 0.0); _ps += max(-_ds, 0.0)
                _gm += max(_dm, 0.0); _pm2 += max(-_dm, 0.0)
                _nint += 1
        # OU PASSE LA NEIGE ENTRE LA CHUTE ET LE MANTEAU ? Les deux mesures precedentes
        # encadrent cette etape sans la couvrir : l'apport est ample (la regle fournit
        # 1.14 a 1.24 fois l'accumulation mesuree) et la perte APRES accumulation est
        # normale (25.2 % contre 22.9 %), mais le manteau simule n'accumule que 59 % du
        # mesure. On cumule donc, sur LES MEMES intervalles, la neige que la regle
        # produit au noeud du site (2026-08-20).
        _snow_reg = 0.0
        _sr = 3.0                                  # marge : jours de l'intervalle
        for _sid, _g in _m.sort_values("date").groupby("swe_station_id"):
            _dt = _pdm.DatetimeIndex(_g["date"]); _nd0 = int(_g["node_idx"].iloc[0])
            for _k in range(1, len(_g)):
                _nj = (_dt[_k] - _dt[_k - 1]).days
                if not (1 <= _nj <= 31) or _dt[_k].month not in (12, 1, 2):
                    continue
                _i0 = _pos.get(_pdm.Timestamp(_dt[_k - 1]).normalize())
                _i1 = _pos.get(_pdm.Timestamp(_dt[_k]).normalize())
                if _i0 is None or _i1 is None or _i1 <= _i0:
                    continue
                _tn = FORCING[_i0 + 1:_i1 + 1, _nd0, 1].cpu().numpy()
                _tx = FORCING[_i0 + 1:_i1 + 1, _nd0, 2].cpu().numpy()
                _pp = FORCING[_i0 + 1:_i1 + 1, _nd0, 0].cpu().numpy()
                _sseuil = float(model.vertical_column.t_neige_seuil)
                _r = np.clip((_tx - _sseuil) / (_tx - _tn + 1e-6), 0.0, 1.0)
                _r = np.where(_tx < _sseuil, 0.0, _r)
                _r = np.where(_tn >= _sseuil, 1.0, _r)
                _snow_reg += float(np.nansum(_pp * (1.0 - _r)))
        if _nint:
            print(f"[etl] neige tombee selon la regle sur ces memes intervalles : "
                  f"{_snow_reg:.0f} mm")

        if _nint:
            print(f"[etl] neige, pertes dec-fev sur {_nint} intervalles APPARIES "
                  f"(memes dates, memes sites) :")
            print(f"        simule : hausses {_gs:7.0f} mm | baisses {_ps:7.0f} mm | "
                  f"perte {_ps / max(_gs, 1e-9):5.1%}")
            print(f"        mesure : hausses {_gm:7.0f} mm | baisses {_pm2:7.0f} mm | "
                  f"perte {_pm2 / max(_gm, 1e-9):5.1%}")
        print("[etl] reference MESUREE (CanSWE seul) : un manteau reel perd 24.6 % de "
              "ce qu'il accumule de decembre a fevrier")

        # LE DEFICIT DE MASSE EST-IL REEL, OU EST-CE LA REPRESENTATIVITE DU SITE ?
        # Un site nivometrique est souvent en clairiere alors que le troncon porte sa
        # foret, et la canopee intercepte : la litterature donne 20-40 % d'ecart en
        # foret boreale, soit exactement l'ampleur mesuree. Si le deficit SUIT la
        # fraction forestiere, c'est l'interception et il n'y a rien a corriger ;
        # s'il est UNIFORME, la masse manque vraiment.
        # f_forest est une colonne NORMALISEE du tenseur territorial ; get_physical()
        # ne rend que les quelques colonnes de-normalisees. On lit donc la valeur BRUTE
        # dans la base. Et on imprime l'echec au lieu de l'avaler : la premiere version
        # de ce bloc ne s'est jamais executee, sans un mot (2026-08-20).
        _ff = None
        try:
            import duckdb as _dd
            _cf = _dd.connect(_db, read_only=True)
            _ff = _cf.execute(
                "SELECT f_forest FROM territorial ORDER BY node_idx").df()["f_forest"].values
            # La colonne de la base est NORMALISEE (elle va de -3.7 a 1.0 sur OUTV),
            # comme mean_elevation_m. Les quartiles restent valides -- une
            # normalisation est croissante -- mais les bornes affichees seraient
            # illisibles. On revient donc aux fractions REELLES du parquet provincial.
            import pandas as _pdf
            _rwf = _pdf.read_parquet(f"{_paths.DATA_ROOT}/quebec/territorial-raw-QC.parquet")
            _rwf = _rwf[_rwf.region == REG]
            if len(_rwf) == len(_ff):
                _ff = _rwf["f_forest"].values
            _cf.close()
        except Exception as _e:
            print(f"[etl] neige : fraction forestiere indisponible ({type(_e).__name__}: {_e})")
        if _ff is not None:
            _m["f_foret"] = _ff[_m["node_idx"].values]
            _winter = _m[_pdm.DatetimeIndex(_m["date"]).month.isin([1, 2, 3])]
            _q = _pdm.qcut(_winter["f_foret"], 4, duplicates="drop")
            print(f"{'fraction forestiere':>22s} {'n':>6s} {'sim/mes':>8s}")
            for _b, _g in _winter.groupby(_q, observed=True):
                print(f"{str(_b):>22s} {len(_g):6d} "
                      f"{_g.sim.sum()/max(_g.swe_mm.sum(), 1e-9):8.2f}")
            print("[etl] lecture : ratio qui DECROIT avec la foret = interception "
                  "(attendu, rien a corriger) ; ratio PLAT = masse reellement manquante")

# COMPARAISON AU MEMBRE HYDROTEL, memes stations, memes jours, meme protocole.
# ETL_CMP_HYDROTEL=MG24HK. Sert a repondre a UNE question : un ecart mensuel est-il
# NOTRE defaut ou un defaut PARTAGE (donc du forcage) ? Sans ce cote a cote, on repare
# a l'aveugle. Ajoute le 2026-08-20 apres constat d'un retard d'un mois sur la crue.
if os.environ.get("ETL_CMP_HYDROTEL"):
    import xarray as _xrh
    from meandre.adapters.physitel.hydrotel_calib import provincial_matching as _appm
    _mb = os.environ["ETL_CMP_HYDROTEL"]
    try:
        _z = _xrh.open_zarr(f"{_paths.RQH_ROOT}/"
                            f"06_posttraitement/posttraitement_{_mb}.zarr")
        _cols = _appm(REG, [int(r["node_ids"][int(_i)]) for _i in td.station_idx.cpu().numpy()],
                      np.asarray(_z["troncon_id"].values).astype(str))
        _t0h, _t1h = str(times[np.flatnonzero(sl)[0]])[:10], str(times[np.flatnonzero(sl)[-1]])[:10]
        _qh = _z["Dis"].sel(time=slice(_t0h, _t1h)).transpose("time", "troncon_idx").values[
            :, [_c if _c is not None else 0 for _c in _cols]]
        _z.close()
        _nT = min(len(_qo_np), len(_qh))
        _raph, _kh = [], []
        for _m in range(1, 13):
            _k = _mo[:_nT] == _m
            if _k.sum() < 10:
                _raph.append(float("nan")); continue
            _raph.append(float(np.nanmedian(np.nansum(_qh[:_nT][_k], 0)
                                            / np.clip(np.nansum(_qo_np[:_nT][_k], 0), 1e-9, None))))
        for _s in range(_qh.shape[1]):
            _v = ~np.isnan(_qo_np[:_nT, _s]) & ~np.isnan(_qh[:_nT, _s])
            if _v.sum() < 60: continue
            _kh.append(float(kge_fn(torch.tensor(_qo_np[:_nT, _s][_v]), torch.tensor(_qh[:_nT, _s][_v]))))
        print(f"[etl] Hydrotel {_mb} : KGE median {np.median(_kh):.4f}")
        print(f"[etl] Hydrotel {_mb} par mois : " + " ".join(
            f"{_m:02d}={_rr:.3f}" for _m, _rr in zip(range(1, 13), _raph)))
        _hr, _hb, _hg = _components(_qo_np[:_nT], _qh[:_nT])
        print(f"[etl] Hydrotel {_mb} composantes : r={_hr:.4f} beta={_hb:.4f} gamma={_hg:.4f}")
        print(f"[etl] ecart NOUS-EUX composantes : r={_cr - _hr:+.4f} beta={_cb - _hb:+.4f} gamma={_cg - _hg:+.4f}")
        print("[etl] ecart NOUS-EUX par mois  : " + " ".join(
            f"{_m:02d}={_a - _b:+.3f}" for _m, (_a, _b) in enumerate(zip(_rap, _raph), 1)))
    except Exception as _e:
        print(f"[etl] comparaison Hydrotel impossible : {type(_e).__name__}: {_e}")
if _fold_test is not None:
    kf = []
    for _s in _fold_test:
        v = ~torch.isnan(qo_test[:, _s]) & ~torch.isnan(Qs[:, _s])
        if v.sum() < 60:
            continue
        kf.append(float(kge_fn(qo_test[v, _s], Qs[v, _s])))
    if kf:
        kf = np.array(kf)
        print(f"[etl] PLI {_FOLD} - jauges JAMAIS VUES : n={len(kf)} | "
              f"median {np.median(kf):.4f} | mean {kf.mean():.4f}")
    _vus = [i for i in range(qo_test.shape[1]) if i not in _fold_test]
    kv = []
    for _s in _vus:
        v = ~torch.isnan(qo_test[:, _s]) & ~torch.isnan(Qs[:, _s])
        if v.sum() >= 60:
            kv.append(float(kge_fn(qo_test[v, _s], Qs[v, _s])))
    if kv:
        print(f"[etl] PLI {_FOLD} - jauges VUES a l'entrainement : n={len(kv)} | "
              f"median {np.median(kv):.4f}")
print("[etl] DONE")
# SORTIE FRANCHE (dette #20, 2026-08-25). Un run TERMINE restait vivant onze heures en
# gardant la carte : les evaluations de membres sont passees de 7 min a 2h15 par
# contention. La cause exacte (thread de chargeur non ferme ? handle CUDA ?) reste a
# trouver ; en attendant, on ne laisse plus l'interpreteur decider quand mourir.
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
