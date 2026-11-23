"""Sorties du champ spatial imposées par tronçon depuis une table (`spatial.imposed_fields`).

Une grandeur que le débit n'identifie pas se cale sur une observation indépendante, puis entre dans le modèle comme une contrainte et non comme un terme de perte. La carte de fonte en est le premier cas (registre R634) : calée sur le calendrier de la grille NEISIM par la sonde `probe.snow_calendar`, elle remplace la sortie du champ sur les tronçons où la table porte une valeur.

Table parquet : `region`, `troncon` (identifiant local du tronçon dans son territoire), puis une colonne par sortie du champ imposée, nommée comme la sortie (`C_f`, `T_melt`...). Une valeur absente ou non finie laisse la sortie du champ sur ce tronçon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def read_imposed_fields(path: str, territories) -> dict[str, np.ndarray]:
    """Valeurs imposées dans l'ordre des tronçons du domaine, NaN où la table n'en porte pas.

    `territories` : (nom, identifiants locaux des tronçons, décalage, taille) par territoire, comme les rend le pilote.
    """
    table = pd.read_parquet(path)
    missing = {"region", "troncon"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} : colonnes absentes {sorted(missing)}")
    table = table.assign(region=table["region"].astype(str).str.lower(), troncon=table["troncon"].astype("int64"))
    if table.duplicated(["region", "troncon"]).any():
        raise ValueError(f"{path} : tronçons en double")
    fields = [c for c in table.columns if c not in ("region", "troncon")]
    n_nodes = sum(int(size) for _, _, _, size in territories)
    out = {name: np.full(n_nodes, np.nan) for name in fields}
    for name, ids, offset, size in territories:
        local = pd.DataFrame({"region": str(name).lower(), "troncon": np.asarray(ids).astype("int64")}).merge(table, on=["region", "troncon"], how="left")
        if len(local) != int(size):
            raise ValueError(f"{name} : {len(local)} tronçons alignés, {size} attendus")
        for field in fields:
            out[field][int(offset):int(offset) + int(size)] = local[field].to_numpy(dtype=float)
    for field in fields:
        out[field][~np.isfinite(out[field])] = np.nan
    return out
