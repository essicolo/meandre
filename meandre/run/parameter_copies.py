"""Plusieurs jeux de paramètres dans une seule simulation : copies d'un même sous-bassin, un jeu de facteurs par copie.

Le coût d'une passe sur la carte graphique ne dépend presque pas du nombre de tronçons : 960 copies d'une chaîne de 30 tronçons coûtent 1,6 fois le prix de 96 (A40, 2026-12-03). Le pilote répète le territoire (`ETL_REGION=slso,slso,...`) sous `ETL_SUBBASIN`, et `ETL_MULT_COPIES` donne un fichier json `{"fields": [...], "factors": [[...], ...]}` : une ligne par copie, une colonne par sortie du champ.
"""
from __future__ import annotations

import json

import torch


def read_copies(path: str) -> tuple[list[str], list[list[float]]]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    fields, factors = list(doc["fields"]), [[float(x) for x in row] for row in doc["factors"]]
    if any(len(row) != len(fields) for row in factors):
        raise ValueError(f"{path} : chaque ligne de facteurs doit porter {len(fields)} valeurs, une par champ")
    return fields, factors


def node_multipliers(fields: list[str], factors: list[list[float]], sizes: list[int], device=None) -> dict[str, torch.Tensor]:
    """Facteur de chaque tronçon et de chaque champ ; `sizes` est le nombre de tronçons de chaque copie, dans l'ordre du domaine."""
    if len(factors) != len(sizes):
        raise ValueError(f"{len(factors)} jeux de facteurs pour {len(sizes)} copies")
    table = torch.tensor(factors, dtype=torch.float32, device=device)
    counts = torch.tensor(sizes, device=device)
    return {name: torch.repeat_interleave(table[:, j], counts) for j, name in enumerate(fields)}


def window(times, start: str, end: str) -> tuple[int, int]:
    """Indices [début, fin) d'une passe qui ne simule que du jour `start` au jour `end`, dates comprises."""
    import pandas as pd

    t = pd.DatetimeIndex(times)
    i, j = int(t.searchsorted(pd.Timestamp(start))), int(t.searchsorted(pd.Timestamp(end), side="right"))
    if not 0 <= i < j <= len(t):
        raise ValueError(f"fenetre vide : {start} a {end}")
    return i, j
