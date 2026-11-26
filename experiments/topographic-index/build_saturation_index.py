"""Distribution de a / tan(beta) par tronçon, depuis l'altitude de PHYSITEL (100 m), pour l'aire saturée commandée par la nappe.

a est l'aire drainée en amont par mètre de courbe de niveau (m), beta la pente locale. Sous la nappe de versant de Dupuit (débit de base 2 K h² / L² par unité de surface, transmissivité K h), une cellule est saturée quand le flux venu de l'amont dépasse ce que la nappe transmet : a / tan(beta) ≥ L² / (2 h), avec L la longueur de versant et h la charge. La table donne, par tronçon, ln(a / tan beta) aux fractions de dépassement FRACTIONS : la part saturée se lit par interpolation.

Cellules écartées : hors territoire, sur le réseau de rivières de PHYSITEL (toujours en eau, comptées par la fraction d'eau libre) et dans les lacs.

    python experiments/topographic-index/build_saturation_index.py <dossier de sortie> MONT [SLSO ...]
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import rasterio
from pysheds.grid import Grid
from rasterio import features

from meandre.adapters.physitel.hydrotel_calib import _parse_reach

np.in1d = np.isin  # pysheds appelle encore np.in1d, retiré de numpy 2
FRACTIONS = (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001)
SLOPE_FLOOR = 1e-3  # pente plancher des plats, sans dimension : en dessous, l'altitude à 100 m (au mètre près) ne mesure plus la pente


def build(territory: str, platforms: str) -> pl.DataFrame:
    d = Path(platforms) / "LN24HA" / f"{territory.upper()}_LN24HA_2020" / "physitel"
    grid = Grid.from_raster(str(d / "altitude.tif"))
    dem = grid.read_raster(str(d / "altitude.tif"))
    cell = abs(grid.affine.a)
    inflated = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
    acc = np.asarray(grid.accumulation(grid.flowdir(inflated)), dtype="float64")
    z = np.where(np.asarray(dem) == -999.0, np.nan, np.asarray(dem, dtype="float64"))
    gy, gx = np.gradient(z, cell)
    lam = np.log((acc + 1.0) * cell / np.maximum(np.hypot(gx, gy), SLOPE_FLOOR))
    with rasterio.open(d / "uhrh.tif") as src:
        uhrh = src.read(1)
        transform, shape = src.transform, src.shape
    wet = np.zeros(shape, dtype=bool)
    for name in ("rivieres.shp", "lacs.shp"):
        if (d / name).exists():
            g = gpd.read_file(d / name)
            g = g[g.geometry.notna() & ~g.geometry.is_empty]
            if len(g):
                wet |= features.rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=transform, all_touched=True, dtype="uint8").astype(bool)
    ok = np.isfinite(lam) & (uhrh > 0) & ~wet
    reach_of = {}
    for t in _parse_reach(d / "troncon.trl"):
        for u in t["uhrh_ids"]:
            reach_of[abs(int(u))] = int(t["id"])
    reach = np.vectorize(lambda u: reach_of.get(abs(int(u)), 0), otypes=[np.int64])(uhrh[ok])
    values = lam[ok]
    order = np.argsort(reach, kind="stable")
    reach, values = reach[order], values[order]
    ids, starts = np.unique(reach, return_index=True)
    rows = []
    for i, r in enumerate(ids):
        if r == 0:
            continue
        v = values[starts[i]:(starts[i + 1] if i + 1 < len(ids) else len(values))]
        row = {"territory": territory.lower(), "node_id": int(r), "n_cells": int(v.size)}
        q = np.quantile(v, [1.0 - f for f in FRACTIONS])
        row.update({f"lam_{f:g}": float(x) for f, x in zip(FRACTIONS, q)})
        rows.append(row)
    out = pl.DataFrame(rows)
    print(f"{territory} : {out.height} tronçons, {int(ok.sum())} cellules gardées, {int(wet.sum())} sur rivières ou lacs ; ln(a / tan beta) médian {float(np.median(values)):.2f}, centiles 90 / 99 : {float(np.quantile(values, 0.9)):.2f} / {float(np.quantile(values, 0.99)):.2f}", flush=True)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir, territories = Path(sys.argv[1]), sys.argv[2:]
    platforms = "C:/Users/parse01/documents-locaux/GitHub/plateformes-hydrotel"
    for t in territories:
        build(t, platforms).write_parquet(out_dir / f"{t.lower()}.parquet")
