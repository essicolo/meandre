"""Profondeur du roc par tronçon, depuis la carte mondiale de Shangguan et al. (2017), profondeur absolue du roc (BDTICM, cm, 250 m).

Source : ISRIC, https://files.isric.org/soilgrids/former/2017-03-10/data/BDTICM_M_250m_ll.tif (accès libre, 8,5 Go). Shangguan, W., Hengl, T., Mendes de Jesus, J., Yuan, H. et Dai, Y. (2017), Mapping the global depth to bedrock for land surface modeling, Journal of Advances in Modeling Earth Systems, 9, 65-88, doi:10.1002/2016MS000686.

Étape 1 (`fenetre`) : la fenêtre du Québec est lue à distance dans l'aperçu au facteur 2 du fichier (environ 500 m) et écrite en local. Étape 2 (`troncons`) : pour chaque territoire, la carte est rééchantillonnée sur la grille des unités hydrologiques de PHYSITEL (100 m, moyenne) et moyennée sur chaque tronçon ; la table donne, par tronçon, la moyenne, la médiane et les centiles 10 et 90 en mètres.

    python experiments/bedrock-depth/build_depth_to_bedrock.py fenetre <carte-quebec.tif>
    python experiments/bedrock-depth/build_depth_to_bedrock.py troncons <carte-quebec.tif> <dossier des bases DuckDB> <sortie.parquet> ABIT CNDA ...
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import from_bounds

URL = "/vsicurl/https://files.isric.org/soilgrids/former/2017-03-10/data/BDTICM_M_250m_ll.tif"
QUEBEC_BOUNDS = (-80.0, 44.9, -56.8, 63.0)  # lon min, lat min, lon max, lat max, en degrés : enveloppe des quinze territoires
OVERVIEW_FACTOR = 2  # aperçu interne du fichier, environ 500 m


def read_window(out_path: str) -> None:
    with rasterio.open(URL) as src:
        window = from_bounds(*QUEBEC_BOUNDS, transform=src.transform).round_offsets().round_lengths()
        shape = (int(window.height) // OVERVIEW_FACTOR, int(window.width) // OVERVIEW_FACTOR)
        data = src.read(1, window=window, out_shape=shape, resampling=Resampling.average)
        transform = src.window_transform(window) * rasterio.Affine.scale(window.width / shape[1], window.height / shape[0])
        profile = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="int32", crs=src.crs, transform=transform, nodata=src.nodata, compress="deflate", tiled=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
    valid = data[data != profile["nodata"]]
    print(f"fenêtre écrite : {out_path}, {shape[0]} x {shape[1]} cellules ; profondeur du roc médiane {np.median(valid) / 100:.1f} m, centiles 10 et 90 {np.quantile(valid, 0.1) / 100:.1f} et {np.quantile(valid, 0.9) / 100:.1f} m", flush=True)


def reach_table(map_path: str, territory: str, platforms: str) -> pl.DataFrame:
    from meandre.adapters.physitel.hydrotel_calib import _parse_reach
    d = Path(platforms) / "LN24HA" / f"{territory.upper()}_LN24HA_2020" / "physitel"
    with rasterio.open(d / "uhrh.tif") as g:
        uhrh = g.read(1)
        grid_transform, grid_crs, shape = g.transform, g.crs, g.shape
    depth = np.full(shape, np.nan, dtype="float64")
    with rasterio.open(map_path) as src:
        reproject(source=rasterio.band(src, 1), destination=depth, src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata, dst_transform=grid_transform, dst_crs=grid_crs, dst_nodata=np.nan, resampling=Resampling.average)
    depth = depth / 100.0
    reach_of = {}
    for t in _parse_reach(d / "troncon.trl"):
        for u in t["uhrh_ids"]:
            reach_of[abs(int(u))] = int(t["id"])
    ok = (uhrh > 0) & np.isfinite(depth)
    reach = np.vectorize(lambda u: reach_of.get(abs(int(u)), 0), otypes=[np.int64])(uhrh[ok])
    values = depth[ok]
    order = np.argsort(reach, kind="stable")
    reach, values = reach[order], values[order]
    ids, starts = np.unique(reach, return_index=True)
    rows = []
    for i, r in enumerate(ids):
        if r == 0:
            continue
        v = values[starts[i]:(starts[i + 1] if i + 1 < len(ids) else len(values))]
        rows.append({"territory": territory.lower(), "node_id": int(r), "n_cells": int(v.size), "depth_to_bedrock_m": float(v.mean()), "depth_to_bedrock_median_m": float(np.median(v)), "depth_to_bedrock_p10_m": float(np.quantile(v, 0.1)), "depth_to_bedrock_p90_m": float(np.quantile(v, 0.9))})
    out = pl.DataFrame(rows)
    print(f"{territory} : {out.height} tronçons ; profondeur du roc moyenne par tronçon : médiane {out['depth_to_bedrock_m'].median():.1f} m, centiles 10 et 90 {out['depth_to_bedrock_m'].quantile(0.1):.1f} et {out['depth_to_bedrock_m'].quantile(0.9):.1f} m", flush=True)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "fenetre":
        read_window(sys.argv[2])
    else:
        import duckdb
        platforms = "C:/Users/parse01/documents-locaux/GitHub/plateformes-hydrotel"
        parts = []
        for t in sys.argv[5:]:
            table = reach_table(sys.argv[2], t, platforms)
            nodes = pl.from_arrow(duckdb.connect(f"{sys.argv[3]}/{t.lower()}.duckdb", read_only=True).sql("select node_id, lon, lat from nodes where not is_lake").arrow())
            parts.append(nodes.join(table, on="node_id").select("territory", "node_id", "lon", "lat", pl.exclude("territory", "node_id", "lon", "lat")))
        out = pl.concat(parts)
        out.write_parquet(sys.argv[4])
        print(f"province : {out.height} tronçons, profondeur du roc moyenne par tronçon : médiane {out['depth_to_bedrock_m'].median():.1f} m, centiles 10 et 90 {out['depth_to_bedrock_m'].quantile(0.1):.1f} et {out['depth_to_bedrock_m'].quantile(0.9):.1f} m, minimum {out['depth_to_bedrock_m'].min():.2f} m -> {sys.argv[4]}")
