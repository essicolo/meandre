"""Paramètres de Mualem-van Genuchten par classe de texture USDA (`column.vg_direct`, 2026-11-30).

La classe d'un tronçon se lit sur le triangle des textures de l'USDA à partir de ses fractions de sable, de limon et d'argile ; la table (`column.vg_texture_table`, par exemple celle de Carsel et Parrish 1988) donne pour chaque classe theta_r, theta_s, alpha (1/m) et n. Sous `column.vg_direct`, theta_r est pris tel quel par tronçon et n'est pas appris ; alpha et n servent de centres aux priors des sorties vg_alpha_* et vg_n_* du champ, bornés à la plage déclarée des sorties.

Limites des classes : règles du Soil Survey Manual (USDA 1993 et 2017, figure 3-16), en pourcentages, appliquées dans l'ordre ci-dessous ; chaque point du triangle tombe dans exactement une classe (banc tests/test_vg_direct.py).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CLASSES = ("sand", "loamy_sand", "sandy_loam", "loam", "silt", "silt_loam", "sandy_clay_loam", "clay_loam", "silty_clay_loam", "sandy_clay", "silty_clay", "clay")


def usda_class(sand, clay) -> np.ndarray:
    """Classe USDA de chaque point, d'après les fractions de sable et d'argile (0 à 1) ; le limon est le reste. Fractions non finies : chaîne vide."""
    sand = np.asarray(sand, dtype=float)
    clay = np.asarray(clay, dtype=float)
    ok = np.isfinite(sand) & np.isfinite(clay)
    s = np.clip(np.where(ok, sand, 0.0), 0.0, 1.0)
    c = np.clip(np.where(ok, clay, 0.0), 0.0, 1.0)
    total = np.maximum(s + c, 1.0)
    s, c = 100.0 * s / total, 100.0 * c / total
    si = 100.0 - s - c
    rules = [
        si + 1.5 * c < 15.0,
        (si + 1.5 * c >= 15.0) & (si + 2.0 * c < 30.0),
        ((c >= 7.0) & (c < 20.0) & (s > 52.0) & (si + 2.0 * c >= 30.0)) | ((c < 7.0) & (si < 50.0) & (si + 2.0 * c >= 30.0)),
        (c >= 7.0) & (c < 27.0) & (si >= 28.0) & (si < 50.0) & (s <= 52.0),
        (si >= 80.0) & (c < 12.0),
        ((si >= 50.0) & (c >= 12.0) & (c < 27.0)) | ((si >= 50.0) & (si < 80.0) & (c < 12.0)),
        (c >= 20.0) & (c < 35.0) & (si < 28.0) & (s > 45.0),
        (c >= 27.0) & (c < 40.0) & (s > 20.0) & (s <= 45.0),
        (c >= 27.0) & (c < 40.0) & (s <= 20.0),
        (c >= 35.0) & (s > 45.0),
        (c >= 40.0) & (si >= 40.0),
        (c >= 40.0) & (s <= 45.0) & (si < 40.0),
    ]
    out = np.select(rules, CLASSES, default="")
    return np.where(ok, out, "")


def resolve_path(path: str) -> str:
    """Chemin de la table : gabarit {DERIVES} remplacé par MEANDRE_DERIVES, sinon relatif à la racine du dépôt."""
    p = os.path.expandvars(str(path).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if not os.path.isabs(p):
        p = str(Path(__file__).resolve().parents[2] / p)
    return p


def read_table(path: str) -> dict[str, dict[str, float]]:
    """Table par classe : {classe: {theta_r, theta_s, alpha_per_m, n}} ; les douze classes doivent y être."""
    import pandas as pd
    t = pd.read_csv(resolve_path(path), comment="#")
    need = {"class", "theta_r", "theta_s", "alpha_per_m", "n"}
    if not need <= set(t.columns):
        raise ValueError(f"table de van Genuchten {path} : colonnes {sorted(need)} attendues, lues {list(t.columns)}")
    table = {str(r["class"]): {k: float(r[k]) for k in ("theta_r", "theta_s", "alpha_per_m", "n")} for _, r in t.iterrows()}
    missing = set(CLASSES) - set(table)
    if missing:
        raise ValueError(f"table de van Genuchten {path} : classes absentes {sorted(missing)}")
    return table


def per_reach(sand, clay, table: dict, fallback: tuple[float, float]) -> dict[str, np.ndarray]:
    """theta_r, theta_s, alpha (1/m), n et classe de chaque tronçon ; texture absente, celle de `fallback` (sable, argile)."""
    sand = np.asarray(sand, dtype=float)
    clay = np.asarray(clay, dtype=float)
    known = np.isfinite(sand) & np.isfinite(clay)
    cls = usda_class(np.where(known, sand, fallback[0]), np.where(known, clay, fallback[1]))
    out = {k: np.array([table[c][k] for c in cls], dtype=float) for k in ("theta_r", "theta_s", "alpha_per_m", "n")}
    out["class"] = cls
    out["known"] = known
    return out
