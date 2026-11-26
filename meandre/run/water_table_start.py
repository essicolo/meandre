"""Extrait la profondeur de la nappe d'un jour donné d'une simulation enregistrée, pour servir de nappe de départ (`groundwater.initial_depth_table`).

Chaque cache par tronçon (`ETL_DUMP_REACH=<nom>.npz`) porte les coordonnées des tronçons ; la série journalière voisine (`<nom>-journalier.npz`) porte la profondeur de la nappe jour par jour, dans le même ordre. Plusieurs caches (territoires) se réunissent en une table ; un tronçon présent deux fois garde sa dernière valeur.

    python -m meandre.run.water_table_start sortie.parquet 2012-01-01 cache-mont.npz cache-gasp.npz

Choisir un jour de la même saison que le début du forçage (1er janvier) : la table sert au départ à froid du 1er janvier 2000.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def extract(caches: list, day: str, out) -> pd.DataFrame:
    """Écrit dans `out` la table (lon, lat, water_table_depth_m) du jour `day` (AAAA-MM-JJ) des caches donnés."""
    parts = []
    for cache in caches:
        cache = Path(cache)
        coords = np.load(cache)["coords"]
        daily = np.load(cache.with_name(cache.stem + "-journalier.npz"))
        dates = daily["dates"].astype(str)
        if "profondeur_nappe" not in daily.files:
            raise ValueError(f"{cache} : la serie journaliere ne porte pas profondeur_nappe (nappe libre absente ou ETL_DUMP_REACH_DIAG=0)")
        hit = np.flatnonzero(dates == day)
        if hit.size == 0:
            raise ValueError(f"{cache} : le jour {day} est hors de la simulation ({dates[0]} a {dates[-1]})")
        depth = daily["profondeur_nappe"][hit[0]]
        parts.append(pd.DataFrame({"lon": coords[:, 0].astype(np.float64), "lat": coords[:, 1].astype(np.float64), "water_table_depth_m": depth.astype(np.float64)}))
        print(f"[nappe] {cache.name} : {depth.size} troncons au {day}, profondeur moyenne {float(np.nanmean(depth)):.2f} m")
    table = pd.concat(parts, ignore_index=True)
    key = np.round(table["lon"], 4).astype(str) + "," + np.round(table["lat"], 4).astype(str)
    table = table[~key.duplicated(keep="last")].reset_index(drop=True)
    table.to_parquet(out, index=False)
    print(f"[nappe] table de depart ecrite : {out} ({len(table)} troncons)")
    return table


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("usage : python -m meandre.run.water_table_start <sortie.parquet> <AAAA-MM-JJ> <cache.npz> [cache.npz ...]")
    extract(sys.argv[3:], sys.argv[2], sys.argv[1])
