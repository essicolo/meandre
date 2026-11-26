"""Aire saturée commandée par la nappe de versant (`column.saturated_area_law = "water_table"`, 2026-11-25).

La nappe de Dupuit du tronçon rend q = 2 K h² / L² par unité de surface, avec une transmissivité K h (K conductivité latérale, h charge au-dessus du lit, L longueur de versant). En régime permanent, une cellule reçoit de l'amont le flux q · a par mètre de courbe de niveau (a : aire drainée par mètre de courbe de niveau, m) et peut en transmettre K h tan(beta) (beta : pente locale). Elle est saturée quand q · a ≥ K h tan(beta), soit

    a / tan(beta) ≥ L² / (2 h)

La conductivité se simplifie : le critère ne lit que la topographie (a / tan beta par cellule, altitude de PHYSITEL), la longueur de versant et l'état de la nappe. C'est le critère de saturation de O'Loughlin (1986) appliqué à la nappe du modèle. La part saturée du tronçon est la part de ses cellules au-dessus du seuil ; la pluie qui y tombe ruisselle. Nappe haute, l'aire saturée et la réponse aux pluies croissent ; nappe basse, rien ne ruisselle : crue et étiage ne se disputent plus la même eau selon l'humidité d'une couche de surface (R670 à R673).

La table (`column.saturation_index_table`, `experiments/topographic-index/build_saturation_index.py`) donne par tronçon ln(a / tan beta) à des fractions de dépassement fixes.
"""
from __future__ import annotations

import os

import torch
from torch import Tensor

from meandre.utils import settings

_CACHE: dict = {}
PREFIX = "lam_"


def saturation_index_at(node_coords: Tensor) -> tuple[Tensor, Tensor]:
    """Table de ln(a / tan beta) par tronçon, (n, Q) croissante le long de Q, et logarithme des fractions de dépassement, (Q,) décroissant. Appariement aux coordonnées [lon, lat] arrondies à 1e-4 degré ; un tronçon absent (lac, tronçon sans cellule) prend la ligne médiane de la table."""
    import numpy as np
    import pandas as pd
    path = settings.get("column.saturation_index_table")
    if not path:
        raise ValueError("column.saturated_area_law = 'water_table' demande column.saturation_index_table")
    path = os.path.expandvars(str(path).replace("{DERIVES}", os.environ.get("MEANDRE_DERIVES", "")))
    if path not in _CACHE:
        t = pd.read_parquet(path)
        cols = sorted((c for c in t.columns if c.startswith(PREFIX)), key=lambda c: -float(c[len(PREFIX):]))
        fractions = np.array([float(c[len(PREFIX):]) for c in cols])
        values = t[cols].to_numpy().astype(np.float64)
        keys = (np.round(t["lon"].to_numpy().astype(np.float64), 4) * 1e6 + np.round(t["lat"].to_numpy().astype(np.float64), 4)).tolist()
        _CACHE[path] = (dict(zip(keys, range(len(keys)))), values, np.median(values, axis=0), fractions)
    index, values, median, fractions = _CACHE[path]
    c = node_coords.detach().cpu().double().numpy()
    rows = [index.get(k) for k in (np.round(c[:, 0], 4) * 1e6 + np.round(c[:, 1], 4)).tolist()]
    lam = np.stack([median if r is None else values[r] for r in rows])
    return torch.tensor(lam, dtype=torch.float32), torch.log(torch.tensor(fractions, dtype=torch.float32))


def exceedance_fraction(threshold: Tensor, lam: Tensor, log_fraction: Tensor) -> Tensor:
    """Part des cellules de chaque tronçon dont ln(a / tan beta) dépasse `threshold` (n,). Interpolation linéaire du logarithme de la fraction entre les points de la table ; sous le premier point la part est plafonnée à la première fraction, au-delà du dernier la queue se prolonge avec la pente du dernier segment."""
    q = lam.shape[1]
    idx = torch.searchsorted(lam.contiguous(), threshold.detach()[:, None].contiguous()).squeeze(1)
    hi = idx.clamp(1, q - 1)
    lo = hi - 1
    l0 = lam.gather(1, lo[:, None]).squeeze(1)
    l1 = lam.gather(1, hi[:, None]).squeeze(1)
    f0, f1 = log_fraction[lo], log_fraction[hi]
    w = torch.clamp((threshold - l0) / torch.clamp(l1 - l0, min=1e-6), min=0.0)
    return torch.exp(torch.clamp(f0 + w * (f1 - f0), max=float(log_fraction[0])))


def saturated_fraction(head_m: Tensor, length_m: Tensor, lam: Tensor, log_fraction: Tensor) -> Tensor:
    """Part saturée du tronçon : cellules où a / tan(beta) ≥ L² / (2 h). Charge nulle ou négative : aucune cellule saturée."""
    head = torch.clamp(head_m, min=0.0)
    threshold = torch.log(length_m.pow(2) / (2.0 * torch.clamp(head, min=1e-9)))
    fraction = exceedance_fraction(threshold, lam.to(head.dtype), log_fraction.to(head.dtype))
    return torch.where(head > 0.0, fraction, torch.zeros_like(fraction))
