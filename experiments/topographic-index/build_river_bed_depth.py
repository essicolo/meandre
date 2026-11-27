"""Encaissement du réseau par tronçon : hauteur au-dessus du drainage le plus proche (HAND, Nobre et al. 2011), depuis l'altitude de PHYSITEL (100 m).

Chaque cellule suit la direction d'écoulement D8 de l'altitude conditionnée (fosses et dépressions comblées) jusqu'à la première cellule du réseau (rivières et lacs routés de PHYSITEL) ; sa hauteur est l'écart d'altitude entre elle et cette cellule, en m. La table donne, par tronçon, la moyenne, la médiane et les centiles 10 et 90 sur ses cellules hors réseau : la moyenne est l'écart entre la surface moyenne du tronçon et la surface de l'eau de son réseau, soit la profondeur du lit sous la surface à la profondeur du chenal près.

    python experiments/topographic-index/build_river_bed_depth.py <dossier de sortie> SLSO [MONT ...]
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import rasterio
from pysheds.grid import Grid
from pysheds.view import Raster, ViewFinder
from rasterio import features

from meandre.adapters.physitel.hydrotel_calib import _parse_reach

np.in1d = np.isin  # pysheds appelle encore np.in1d, retiré de numpy 2
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)


def build(territory: str, platforms: str) -> pl.DataFrame:
    d = Path(platforms) / "LN24HA" / f"{territory.upper()}_LN24HA_2020" / "physitel"
    grid = Grid.from_raster(str(d / "altitude.tif"))
    dem = grid.read_raster(str(d / "altitude.tif"))
    inflated = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
    fdir = grid.flowdir(inflated, dirmap=DIRMAP)
    with rasterio.open(d / "uhrh.tif") as src:
        uhrh = src.read(1)
        transform, shape = src.transform, src.shape
    if tuple(shape) != tuple(dem.shape):
        raise ValueError(f"grille des UHRH {shape} differente de celle de l'altitude {dem.shape}")
    network = np.zeros(shape, bool)
    for name in ("rivieres.shp", "lacs.shp"):
        if (d / name).exists():
            g = gpd.read_file(d / name)
            g = g[g.geometry.notna() & ~g.geometry.is_empty]
            if len(g):
                network |= features.rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=transform, all_touched=True, dtype="uint8").astype(bool)
    hand = np.asarray(grid.compute_hand(fdir, inflated, Raster(network, viewfinder=ViewFinder(affine=dem.affine, shape=dem.shape, crs=dem.crs, nodata=False)), dirmap=DIRMAP), dtype="float64")
    valid = np.asarray(dem) != -999.0
    ok = np.isfinite(hand) & (hand >= 0) & valid & (uhrh > 0) & ~network
    reach_of = {}
    for t in _parse_reach(d / "troncon.trl"):
        for u in t["uhrh_ids"]:
            reach_of[abs(int(u))] = int(t["id"])
    reach = np.vectorize(lambda u: reach_of.get(abs(int(u)), 0), otypes=[np.int64])(uhrh[ok])
    values = hand[ok]
    order = np.argsort(reach, kind="stable")
    reach, values = reach[order], values[order]
    ids, starts = np.unique(reach, return_index=True)
    rows = []
    for i, r in enumerate(ids):
        if r == 0:
            continue
        v = values[starts[i]:(starts[i + 1] if i + 1 < len(ids) else len(values))]
        rows.append({"territory": territory.lower(), "node_id": int(r), "n_cells": int(v.size), "hand_mean_m": float(v.mean()), "hand_median_m": float(np.median(v)), "hand_p10_m": float(np.quantile(v, 0.1)), "hand_p90_m": float(np.quantile(v, 0.9))})
    out = pl.DataFrame(rows)
    print(f"{territory} : {out.height} tronçons, {int(ok.sum())} cellules ; hauteur moyenne par tronçon : médiane {out['hand_mean_m'].median():.1f} m, centiles 10 / 90 {out['hand_mean_m'].quantile(0.1):.1f} / {out['hand_mean_m'].quantile(0.9):.1f} m", flush=True)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir, territories = Path(sys.argv[1]), sys.argv[2:]
    platforms = "C:/Users/parse01/documents-locaux/GitHub/plateformes-hydrotel"
    for t in territories:
        build(t, platforms).write_parquet(out_dir / f"hand-{t.lower()}.parquet")
