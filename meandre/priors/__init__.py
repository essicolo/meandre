"""Catalogue des priors : la valeur centrale et l'écart de chaque paramètre physique, par tronçon,
tirés des attributs du domaine (étape 3 de l'architecture cible, 2026-10-26).

Le champ spatial n'apprend plus une valeur libre entre deux bornes mais un écart au prior, en
logarithme, pénalisé en proportion de l'écart divisé par l'écart-type du prior. Ce module ne
fait que calculer les centres : la texture par couche donne porosité, capacité au champ, point
de flétrissement et conductivité par la pédotransfert de Saxton et Rawls ; l'épaisseur des dépôts
quaternaires donne celle de la couche profonde. Où la donnée manque, le centre est celui d'un
loam de la littérature, avec le même écart : le prior dit alors seulement « un sol ordinaire ».

Les écarts sont des écarts-types en logarithme : 0,10 sur la porosité veut dire qu'un écart de
10 % coûte une unité de pénalité, un écart de 20 % quatre. Ils sont déclarés ici et non dans le
code du champ, pour qu'un adaptateur ou une recette puisse les remplacer.
"""
from __future__ import annotations

import math

import numpy as np

from meandre.data.pedotransfer import saxton_rawls

# Écart-type en logarithme de chaque famille : réglages déclarés ([priors] sigma_*), parce que ce
# sont des choix de confiance dans une carte, pas des constantes. Seul celui de la conductivité est
# mesuré (perméabilité des levés IRDA, 2026-10-26) ; les autres sont à mesurer.
def sigmas() -> dict[str, float]:
    from meandre.utils import settings
    return {"porosity": settings.get("priors.sigma_porosity"), "theta_fc_frac": settings.get("priors.sigma_theta_fc_frac"), "theta_wp_frac": settings.get("priors.sigma_theta_wp_frac"), "K_sat": settings.get("priors.sigma_k_sat"), "Z2": settings.get("priors.sigma_z2"), "Z3": settings.get("priors.sigma_z3")}
# Texture de repli : loam (sable 0,40, argile 0,20), le sol forestier tempéré de la littérature.
LOAM = (0.40, 0.20)
# Épaisseurs de repli, en mètres : couche 2 fine (Hydrotel pose 0,16 m au sud), couche 3 d'un mètre.
Z1_M, Z2_DEFAULT_M, Z3_DEFAULT_M = 0.10, 0.30, 1.0
LAYERS = (1, 2, 3)
KEYS = tuple(f"{f}_{l}" for f in ("porosity", "theta_fc_frac", "theta_wp_frac", "K_sat") for l in LAYERS) + ("Z2", "Z3")


def _fill(values: np.ndarray | None, n: int, default: float) -> np.ndarray:
    out = np.full(n, float(default))
    if values is not None:
        v = np.asarray(values, dtype=float)
        ok = np.isfinite(v)
        out[ok] = v[ok]
    return out


def soil_priors(n_nodes: int, texture: dict[int, tuple] | None = None, deposit_thickness_m: np.ndarray | None = None, k_sat_3_center_m_per_day: np.ndarray | None = None, k_sub_center_m_per_h: np.ndarray | None = None) -> dict[str, tuple[np.ndarray, float]]:
    """Centres et écarts par tronçon.

    `texture` : par couche, (fraction de sable, fraction d'argile), NaN où la texture manque.
    `deposit_thickness_m` : épaisseur des dépôts meubles, NaN où elle manque.
    `k_sat_3_center_m_per_day` : centre de la conductivité de la couche 3 tiré du dépôt (par
    exemple la conductivité du substratum de la classe de drainage), en m/j ; NaN où il manque,
    la texture s'applique alors (2026-10-27).
    `k_sub_center_m_per_h` : centre du plafond de percolation par tronçon, en m/h, défini partout ;
    sans lui, le plafond n'a pas de prior (2026-11-16).
    Retourne {clé: (centre (n_nodes,), sigma)} pour les clés de `KEYS`.
    """
    SIGMAS = sigmas()
    priors: dict[str, tuple[np.ndarray, float]] = {}
    for layer in LAYERS:
        sand, clay = (texture or {}).get(layer, (None, None))
        s = _fill(sand, n_nodes, LOAM[0])
        c = _fill(clay, n_nodes, LOAM[1])
        sr = saxton_rawls(s, c)
        priors[f"porosity_{layer}"] = (np.asarray(sr["theta_s"], float), SIGMAS["porosity"])
        priors[f"theta_fc_frac_{layer}"] = (np.asarray(sr["theta_fc"] / sr["theta_s"], float), SIGMAS["theta_fc_frac"])
        priors[f"theta_wp_frac_{layer}"] = (np.asarray(sr["theta_wp"] / sr["theta_fc"], float), SIGMAS["theta_wp_frac"])
        priors[f"K_sat_{layer}"] = (np.asarray(sr["k_sat"], float), SIGMAS["K_sat"])
    if k_sat_3_center_m_per_day is not None:
        c3, s3 = priors["K_sat_3"]
        k = np.asarray(k_sat_3_center_m_per_day, dtype=float)
        priors["K_sat_3"] = (np.where(np.isfinite(k), k, c3), s3)
    z2 = np.full(n_nodes, Z2_DEFAULT_M)
    z3 = np.full(n_nodes, Z3_DEFAULT_M)
    if deposit_thickness_m is not None:
        t = np.asarray(deposit_thickness_m, dtype=float)
        ok = np.isfinite(t)
        z3[ok] = np.clip(t[ok] - Z1_M - Z2_DEFAULT_M, 0.2, 4.0)
    priors["Z2"] = (z2, SIGMAS["Z2"])
    priors["Z3"] = (z3, SIGMAS["Z3"])
    if k_sub_center_m_per_h is not None:
        k = np.asarray(k_sub_center_m_per_h, dtype=float)
        if not np.isfinite(k).all():
            raise ValueError("centre du plafond de percolation : une valeur par tronçon, partout")
        from meandre.utils import settings as _settings
        priors["k_sub"] = (k, _settings.get("priors.sigma_k_sub"))
    from meandre.utils import settings
    chosen = [k for k in (settings.get("priors.keys") or "").replace(" ", "").split(",") if k]
    if chosen:
        unknown_keys = set(chosen) - set(priors)
        if unknown_keys:
            raise KeyError(f"priors.keys : sorties inconnues {sorted(unknown_keys)} ; catalogue {list(KEYS)}")
        priors = {k: priors[k] for k in chosen}
    return priors


def summary(priors: dict[str, tuple[np.ndarray, float]]) -> str:
    parts = []
    for k in [k for k in ("porosity_1", "theta_fc_frac_1", "K_sat_1", "Z2", "Z3") if k in priors] or list(priors):
        c, s = priors[k]
        parts.append(f"{k} médiane {np.median(c):.3g} (sigma log {s:.2f})")
    return "priors : " + " ; ".join(parts)
