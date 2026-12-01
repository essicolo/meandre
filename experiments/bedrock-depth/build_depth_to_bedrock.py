"""Profondeur du roc par tronçon, depuis la carte mondiale de Shangguan et al. (2017), profondeur absolue du roc (BDTICM, cm, 250 m).

Source : ISRIC, https://files.isric.org/soilgrids/former/2017-03-10/data/BDTICM_M_250m_ll.tif (accès libre, 8,5 Go). Shangguan, W., Hengl, T., Mendes de Jesus, J., Yuan, H. et Dai, Y. (2017), Mapping the global depth to bedrock for land surface modeling, Journal of Advances in Modeling Earth Systems, 9, 65-88, doi:10.1002/2016MS000686.

Étape 1 (`fenetre`) : la fenêtre est lue à distance dans l'aperçu au facteur 2 du fichier (environ 500 m) et écrite en local. Depuis le 2026-12-01 elle est l'enveloppe des grilles d'unités hydrologiques de PHYSITEL de tous les territoires, élargie de deux cellules de l'aperçu. La fenêtre fixe d'avant (−80,0 à −56,8 degrés de longitude, 44,9 à 63,0 de latitude) coupait la Montérégie (jusqu'à 43,2 degrés de latitude), le Saint-Laurent sud-ouest (44,6), le Labitibi et l'Outaouais moyen (jusqu'à −81,5 degrés de longitude) et l'est de la Côte-Nord E (−55,6) : un millier de tronçons sans lac n'y avaient aucune cellule de carte et prenaient la médiane de la province.

Étape 2 (`troncons`) : pour chaque territoire, la carte est rééchantillonnée sur la grille des unités hydrologiques de PHYSITEL (100 m, moyenne) et moyennée sur chaque tronçon, lacs compris (colonne `source` = `map`). Un tronçon sans cellule finie prend la médiane des `--neighbours` tronçons cartographiés les plus proches de son territoire (`source` = `neighbours`) : aucun tronçon de la base n'est absent de la table. La table donne, par tronçon, la moyenne, la médiane et les centiles 10 et 90 en mètres.

    python experiments/bedrock-depth/build_depth_to_bedrock.py fenetre <carte.tif> [<dossier des plateformes>]
    python experiments/bedrock-depth/build_depth_to_bedrock.py troncons <carte.tif> <dossier des bases DuckDB> <sortie.parquet> [--neighbours 5] ABIT CNDA ...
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
OVERVIEW_FACTOR = 2  # aperçu interne du fichier, environ 500 m
PLATFORMS = "C:/Users/parse01/documents-locaux/GitHub/plateformes-hydrotel"
DEPTH_COLUMNS = ("depth_to_bedrock_m", "depth_to_bedrock_median_m", "depth_to_bedrock_p10_m", "depth_to_bedrock_p90_m")


def territories_bounds(platforms: str, margin_deg: float) -> tuple:
    """Enveloppe (lon min, lat min, lon max, lat max, en degrés) des grilles d'unités hydrologiques de tous les territoires, élargie de margin_deg."""
    from rasterio.warp import transform_bounds
    boxes = []
    for f in sorted(Path(platforms).glob("LN24HA/*_LN24HA_2020/physitel/uhrh.tif")):
        with rasterio.open(f) as g:
            boxes.append(transform_bounds(g.crs, "EPSG:4326", *g.bounds, densify_pts=21))
    if not boxes:
        raise ValueError(f"aucune grille d'unités hydrologiques sous {platforms}")
    return (min(b[0] for b in boxes) - margin_deg, min(b[1] for b in boxes) - margin_deg, max(b[2] for b in boxes) + margin_deg, max(b[3] for b in boxes) + margin_deg)


def read_window(out_path: str, platforms: str) -> None:
    with rasterio.open(URL) as src:
        bounds = territories_bounds(platforms, 2 * OVERVIEW_FACTOR * abs(src.res[0]))
        print(f"enveloppe des territoires : {tuple(round(b, 3) for b in bounds)}", flush=True)
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        shape = (int(window.height) // OVERVIEW_FACTOR, int(window.width) // OVERVIEW_FACTOR)
        data = src.read(1, window=window, out_shape=shape, resampling=Resampling.average)
        transform = src.window_transform(window) * rasterio.Affine.scale(window.width / shape[1], window.height / shape[0])
        profile = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="int32", crs=src.crs, transform=transform, nodata=src.nodata, compress="deflate", tiled=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
    valid = data[data != profile["nodata"]]
    print(f"fenêtre écrite : {out_path}, {shape[0]} x {shape[1]} cellules ; profondeur du roc médiane {np.median(valid) / 100:.1f} m, centiles 10 et 90 {np.quantile(valid, 0.1) / 100:.1f} et {np.quantile(valid, 0.9) / 100:.1f} m", flush=True)


def reach_table(map_path: str, territory: str, platforms: str) -> pl.DataFrame:
    """Moyenne, médiane et centiles 10 et 90 de la profondeur du roc (m) sur les cellules finies de chaque tronçon, lacs compris."""
    from meandre.adapters.physitel.physitel_loader import _parse_reach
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
        rows.append({"node_id": int(r), "n_cells": int(v.size), "source": "map", "depth_to_bedrock_m": float(v.mean()), "depth_to_bedrock_median_m": float(np.median(v)), "depth_to_bedrock_p10_m": float(np.quantile(v, 0.1)), "depth_to_bedrock_p90_m": float(np.quantile(v, 0.9))})
    return pl.DataFrame(rows)


def fill_from_neighbours(nodes: pl.DataFrame, k: int) -> pl.DataFrame:
    """Tronçons sans cellule de carte (source nulle) : médiane des k tronçons cartographiés les plus proches du même territoire.
    Distance en projection équirectangulaire locale (longitude multipliée par le cosinus de la latitude moyenne), suffisante à l'échelle d'un territoire."""
    from scipy.spatial import cKDTree
    known = nodes.filter(pl.col("source") == "map")
    missing = nodes.filter(pl.col("source").is_null())
    if missing.height == 0:
        return nodes
    if known.height < k:
        raise ValueError(f"{known.height} tronçons cartographiés, moins que les {k} voisins demandés")
    c = np.cos(np.deg2rad(float(known["lat"].mean())))
    xy = lambda d: np.column_stack([d["lon"].to_numpy().astype(np.float64) * c, d["lat"].to_numpy().astype(np.float64)])
    _, idx = cKDTree(xy(known)).query(xy(missing), k=k)
    idx = np.atleast_2d(idx).reshape(missing.height, k)
    filled = missing.with_columns(pl.lit("neighbours").alias("source"), pl.lit(0).cast(known["n_cells"].dtype).alias("n_cells"), *[pl.Series(col, np.median(known[col].to_numpy()[idx], axis=1)) for col in DEPTH_COLUMNS])
    return pl.concat([known, filled.select(known.columns)])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "fenetre":
        read_window(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else PLATFORMS)
    else:
        import duckdb
        args = sys.argv[5:]
        neighbours = 5
        if "--neighbours" in args:
            i = args.index("--neighbours")
            neighbours = int(args[i + 1])
            args = args[:i] + args[i + 2:]
        parts = []
        for t in args:
            table = reach_table(sys.argv[2], t, PLATFORMS)
            nodes = pl.from_arrow(duckdb.connect(f"{sys.argv[3]}/{t.lower()}.duckdb", read_only=True).sql("select node_id, lon, lat, is_lake from nodes").arrow())
            joined = nodes.join(table, on="node_id", how="left")
            n_missing = int(joined["source"].is_null().sum())
            joined = fill_from_neighbours(joined, neighbours).with_columns(pl.lit(t.lower()).alias("territory"))
            print(f"{t} : {joined.height} tronçons dont {int(joined['is_lake'].sum())} lacs ; {n_missing} sans cellule de carte, remplis par la médiane de leurs {neighbours} voisins ; profondeur moyenne médiane {joined['depth_to_bedrock_m'].median():.1f} m", flush=True)
            parts.append(joined.select("territory", "node_id", "lon", "lat", "is_lake", "source", "n_cells", *DEPTH_COLUMNS))
        out = pl.concat(parts)
        out.write_parquet(sys.argv[4])
        print(f"province : {out.height} tronçons ({int((out['source'] == 'neighbours').sum())} remplis par voisinage), profondeur du roc moyenne par tronçon : médiane {out['depth_to_bedrock_m'].median():.1f} m, centiles 10 et 90 {out['depth_to_bedrock_m'].quantile(0.1):.1f} et {out['depth_to_bedrock_m'].quantile(0.9):.1f} m, minimum {out['depth_to_bedrock_m'].min():.2f} m -> {sys.argv[4]}")
