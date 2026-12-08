"""Géométrie de versant mesurée par bassin jaugé, tirée des histogrammes croisés hauteur au-dessus du cours d'eau × distance au cours d'eau des feuillets LiDAR (`hand_sheets.py`).

Les positions du versant sont des classes de distance au cours d'eau le long de l'écoulement, fines près de la rivière. Pour chaque bassin et chaque classe : part de l'aire du bassin, étendue le long du versant, hauteur moyenne au-dessus du cours d'eau, part de cellules de cours d'eau, et répartition cumulée de la hauteur dans la classe. Aucune grandeur n'est ajustée.

Avec `--pooled`, une seule distribution, celle de toutes les unités hydrologiques déjà calculées, est donnée à tous les bassins : sonde de l'ordre de grandeur avant que tous les feuillets soient faits.

Usage : hand_basins.py <bassins-quebec.npz> <attributs-quebec.parquet> <dossier des feuillets> <territoire> <seuil ha> <sortie.npz> [--pooled]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from meandre.adapters.physitel.physitel_loader import _parse_reach
from meandre.utils import paths as _paths

PLATE = "LN24HA"
CLASS_OF_BIN = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7])  # classes de distance des feuillets regroupées au-delà de 320 m
SPAN_OF_BIN = np.array([5.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0])  # étendue de chaque classe d'origine, m
N_POS = int(CLASS_OF_BIN.max()) + 1


def main():
    basins, attrs_path, sheets_dir, reg, threshold, out = sys.argv[1:7]
    pooled = "--pooled" in sys.argv
    D = np.load(basins, allow_pickle=True)
    attrs = pd.read_parquet(attrs_path)
    W = D["basin_weights"]
    files = sorted(Path(sheets_dir).glob("*.npz"))
    z0 = np.load(files[0], allow_pickle=True)
    hand_edges, dist_edges = z0["hand_edges"], z0["dist_edges"]
    nh, nd = len(hand_edges) - 1, len(dist_edges) - 1
    assert nd == len(CLASS_OF_BIN)
    tabs = []
    for f in files:
        t = np.load(f, allow_pickle=True)["table"]
        tabs.append(t[t[:, 0] == float(threshold)])
    t = np.concatenate(tabs)
    uhrh = t[:, 1].astype(np.int64)
    n_u = int(uhrh.max()) + 1
    flat = (uhrh * nh + t[:, 2].astype(np.int64)) * nd + t[:, 3].astype(np.int64)
    size = n_u * nh * nd
    count = np.bincount(flat, weights=t[:, 4], minlength=size).reshape(n_u, nh, nd)
    stream = np.bincount(flat, weights=t[:, 5], minlength=size).reshape(n_u, nh, nd)
    hsum = np.bincount(flat, weights=t[:, 6], minlength=size).reshape(n_u, nh, nd)
    print(f"{len(files)} feuillets, {int((count.sum((1, 2)) > 0).sum())} unités hydrologiques, {count.sum() * float(z0['res_m']) ** 2 / 1e6:.0f} km²", flush=True)
    rows = {int(n): i for i, n in zip(attrs.index[attrs.territory == reg], attrs.node_id[attrs.territory == reg])}
    proj = f"{_paths.PLATFORMS_ROOT}/{PLATE}/{reg.upper()}_{PLATE}_2020"
    node_uhrh = {}
    for tr in _parse_reach(Path(f"{proj}/physitel/troncon.trl")):
        i = rows.get(int(tr["id"]))
        if i is not None:
            node_uhrh[i] = [u for u in tr["uhrh_ids"] if u < n_u]
    ids = [str(s) for s in D["station_ids"]]
    nb = len(ids)
    res2 = float(z0["res_m"]) ** 2 / 1e6
    fraction = np.full((nb, N_POS), np.nan)
    span = np.full((nb, N_POS), np.nan)
    elevation = np.full((nb, N_POS), np.nan)
    stream_share = np.full((nb, N_POS), np.nan)
    cdf = np.full((nb, N_POS, nh), np.nan)
    coverage = np.zeros(nb)
    pool = (count.sum(0), stream.sum(0), hsum.sum(0))
    area = attrs.area_km2.to_numpy()
    for b in range(nb):
        nodes = np.flatnonzero(W[b] > 0)
        us = sorted({u for i in nodes for u in node_uhrh.get(i, [])})
        if us:
            c, s, h = count[us].sum(0), stream[us].sum(0), hsum[us].sum(0)
            coverage[b] = c.sum() * res2 / max(area[nodes].sum(), 1e-12)
        if pooled:
            c, s, h = pool
        elif not us or coverage[b] < 0.9:
            continue
        cc = np.zeros((nh, N_POS))
        sc, hc, sp = np.zeros(N_POS), np.zeros(N_POS), np.zeros(N_POS)
        for d in range(nd):
            k = CLASS_OF_BIN[d]
            cc[:, k] += c[:, d]
            sc[k] += s[:, d].sum()
            hc[k] += h[:, d].sum()
            sp[k] += c[:, d].sum() * SPAN_OF_BIN[d]
        tot = cc.sum(0)
        fraction[b] = tot / tot.sum()
        span[b] = sp / np.maximum(tot, 1.0)
        elevation[b] = hc / np.maximum(tot, 1.0)
        stream_share[b] = sc / np.maximum(tot, 1.0)
        below = np.cumsum(cc, 0) / np.maximum(tot, 1.0)[None, :]  # part sous le bord supérieur de chaque classe de hauteur
        cdf[b] = np.concatenate([stream_share[b][None, :], below[:-1]], 0).T  # aux nœuds hand_edges[:-1] : au niveau de la rivière, les seules cellules de cours d'eau
    np.savez_compressed(out, station_ids=np.array(ids, dtype=object), fraction=fraction, span_m=span, elevation_m=elevation, stream_share=stream_share, cdf=cdf, hand_knots_m=hand_edges[:-1], coverage=coverage, threshold_ha=float(threshold), pooled=pooled)
    ok = np.isfinite(fraction[:, 0])
    sl = np.array([s.startswith(reg + ":") for s in ids])
    print(f"{int(ok.sum())} bassins renseignés, dont {int((ok & sl).sum())} du territoire ; couverture d'au moins 90 % : {int((coverage[sl] >= 0.9).sum())} sur {int(sl.sum())}", flush=True)
    k = np.flatnonzero(ok & sl)
    if len(k):
        med = lambda v: np.round(np.nanmedian(v[k], 0), 3).tolist()
        print("part d'aire par position :", med(fraction))
        print("étendue (m) :", med(span))
        print("hauteur moyenne (m) :", med(elevation))
        low = np.array([[np.interp(x, hand_edges[:-1], (cdf[b] * fraction[b][:, None]).sum(0)) for x in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)] for b in k])
        print("part du bassin sous 0 / 0,1 / 0,25 / 0,5 / 1 / 2 m, médiane :", np.round(np.median(low, 0), 3).tolist())


if __name__ == "__main__":
    main()
