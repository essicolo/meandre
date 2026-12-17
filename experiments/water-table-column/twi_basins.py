"""Distribution de l'indice topographique par bassin jaugé, lue sur les grilles de 100 m des territoires (moyenne par bloc de 100 m de l'indice LiDAR du MFFP), pour la part saturée de TOPMODEL généralisé.

Les attributs par bassin du banc sont des moyennes, pondérées par l'aire, des quantiles de chaque tronçon : ce ne sont pas les quantiles du bassin, et la queue mesurée entre 10 et 12 décroît trop lentement pour être extrapolée (E[exp(TWI / 2)] infini sur la moitié des bassins). On relit donc les cellules : quantiles du bassin et E[exp(TWI / n)] exacts, sans queue extrapolée.

Usage : twi_basins.py <bassins-quebec.npz> <attributs-quebec.parquet> <sortie.npz> [exposant n, défaut 2]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from meandre.adapters.physitel.physitel_loader import _parse_reach
from meandre.utils import paths as _paths

PLATE = "LN24HA"
GRIDS = Path(f"{_paths.DATA_ROOT}/derives/reconstruction")
PROBS = np.array([0.0, 0.01, 0.025, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.975, 0.99, 0.995, 0.999, 1.0])
PROBS = np.unique(PROBS)

D = np.load(sys.argv[1], allow_pickle=True)
attrs = pd.read_parquet(sys.argv[2])
n_exp = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
W = D["basin_weights"]
assert W.shape[1] == len(attrs)
cells = {}  # indice de tronçon dans la table -> valeurs de l'indice
for reg in sorted(attrs.territory.unique()):
    f = GRIDS / f"grille-{reg}.npz"
    if not f.exists():
        print(f"{reg} : pas de grille", flush=True)
        continue
    z = np.load(f, allow_pickle=True)
    ids, twi = z["ids"].ravel(), z["twi"].ravel()
    ok = (ids > 0) & np.isfinite(twi)
    order = np.argsort(ids[ok], kind="stable")
    sid, sv = ids[ok][order], twi[ok][order]
    bounds = np.searchsorted(sid, np.arange(sid.max() + 2))
    rows = {int(n): i for i, n in zip(attrs.index[attrs.territory == reg], attrs.node_id[attrs.territory == reg])}
    proj = f"{_paths.PLATFORMS_ROOT}/{PLATE}/{reg.upper()}_{PLATE}_2020"
    for t in _parse_reach(Path(f"{proj}/physitel/troncon.trl")):
        i = rows.get(int(t["id"]))
        if i is None:
            continue
        parts = [sv[bounds[u]:bounds[u + 1]] for u in t["uhrh_ids"] if u + 1 < len(bounds)]
        if parts:
            cells[i] = np.concatenate(parts)
    print(f"{reg} : {sum(1 for i in rows.values() if i in cells)} tronçons sur {len(rows)}", flush=True)

nb = W.shape[0]
quant = np.full((nb, len(PROBS)), np.nan)
mean_exp = np.full(nb, np.nan)
mean = np.full(nb, np.nan)
coverage = np.zeros(nb)
for b in range(nb):
    nodes = np.flatnonzero(W[b] > 0)
    have = [i for i in nodes if i in cells]
    area_all = attrs.area_km2.to_numpy()[nodes].sum()
    area_have = attrs.area_km2.to_numpy()[have].sum() if have else 0.0
    coverage[b] = area_have / max(area_all, 1e-12)
    if not have:
        continue
    v = np.concatenate([cells[i] for i in have]).astype(np.float64)
    quant[b] = np.quantile(v, PROBS)
    mean_exp[b] = np.exp(v / n_exp).mean()
    mean[b] = v.mean()
np.savez_compressed(sys.argv[3], station_ids=D["station_ids"], probs=PROBS, quantiles=quant, mean_exp=mean_exp, exponent=n_exp, mean=mean, coverage=coverage)
ok = coverage > 0.9
print(f"{ok.sum()} bassins couverts à plus de 90 % sur {nb}")
print("seuil n ln E[exp(TWI/n)] :", np.round(np.percentile(n_exp * np.log(mean_exp[ok]), [10, 50, 90]), 2), "| max TWI :", np.round(np.percentile(quant[ok, -1], [10, 50, 90]), 1))
