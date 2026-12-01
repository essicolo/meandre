"""Table de la profondeur du lit par tronçon (groundwater.river_depth_table, et column.river_bed_depth = "hand_plus_channel"), 2026-11-27, revue le 2026-12-01.
river_depth_m = hauteur moyenne au-dessus du drainage du réseau de PHYSITEL (build_river_bed_depth.py) × longueur de versant du GRHQ / longueur de versant de PHYSITEL : pour un versant de pente donnée, la hauteur au-dessus du cours d'eau croît comme la longueur de versant ; le rapport ramène la hauteur au réseau détaillé, petits ruisseaux compris, celui dont la loi de Dupuit lit la longueur de versant. Un tronçon sans rapport défini (lac, ou longueur de PHYSITEL nulle) prend le rapport médian de son territoire.
Depuis le 2026-12-01, avec la table des longueurs de versant corrigée (build_hillslope_length_table.py), la longueur du GRHQ ne dépasse jamais celle de PHYSITEL, les lacs sont gardés (la hauteur au-dessus du drainage d'un lac est mesurée comme celle d'une rivière), et un tronçon absent des tables de hauteur prend la médiane de ses `--neighbours` voisins les plus proches du même territoire : aucun tronçon de la base n'est absent.
Usage : python experiments/topographic-index/build_river_depth_table.py <dossier des tables hand-*.parquet> <dossier des bases DuckDB> <longueur-versant-grhq.parquet> <sortie.parquet> [--neighbours 5]"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

args = sys.argv[1:]
neighbours = 5
if "--neighbours" in args:
    i = args.index("--neighbours")
    neighbours = int(args[i + 1])
    args = args[:i] + args[i + 2:]
hand_dir, base_dir, length_path, out_path = Path(args[0]), Path(args[1]), args[2], args[3]
key = lambda df: df.with_columns(k=(pl.col("lon").cast(pl.Float64).round(4) * 1e6 + pl.col("lat").cast(pl.Float64).round(4)))
lengths = key(pl.read_parquet(length_path)).select("k", "longueur_versant_grhq_m", "longueur_versant_physitel_m")
parts = []
for f in sorted(hand_dir.glob("hand-*.parquet")):
    t = f.stem[5:]
    c = duckdb.connect(str(base_dir / f"{t}.duckdb"), read_only=True)
    nodes = pl.from_arrow(c.sql("select node_id, lon, lat, is_lake from nodes").arrow())
    d = key(nodes).join(pl.read_parquet(f).drop("territory"), on="node_id", how="left").join(lengths, on="k", how="left").with_columns(territory=pl.lit(t))
    d = d.with_columns(ratio=pl.when((pl.col("longueur_versant_physitel_m") > 0) & pl.col("longueur_versant_grhq_m").is_finite() & (pl.col("longueur_versant_grhq_m") <= pl.col("longueur_versant_physitel_m"))).then(pl.col("longueur_versant_grhq_m") / pl.col("longueur_versant_physitel_m")).otherwise(None))
    median_ratio = float(d["ratio"].drop_nans().drop_nulls().median())
    d = d.with_columns(river_depth_m=pl.col("hand_mean_m") * pl.col("ratio").fill_nan(None).fill_null(median_ratio))
    v = d["river_depth_m"].fill_null(np.nan).to_numpy().astype(np.float64)
    known = np.isfinite(v)
    if (~known).any():
        lat, lon = d["lat"].to_numpy().astype(np.float64), d["lon"].to_numpy().astype(np.float64)
        xy = np.column_stack([lon * np.cos(np.deg2rad(lat[known].mean())), lat])
        _, idx = cKDTree(xy[known]).query(xy[~known], k=neighbours)
        v[~known] = np.median(v[known][np.atleast_2d(idx).reshape(int((~known).sum()), neighbours)], axis=1)
    d = d.with_columns(pl.Series("river_depth_m", v), pl.when(pl.Series(known)).then(pl.lit("hand")).otherwise(pl.lit("neighbours")).alias("source"))
    print(f"{t} : {d.height} troncons dont {int(d['is_lake'].sum())} lacs, {int((~known).sum())} sans hauteur remplis par voisinage, rapport median {median_ratio:.2f}, profondeur du lit mediane {np.median(v):.1f} m, centiles 10 / 90 {np.quantile(v, 0.1):.1f} / {np.quantile(v, 0.9):.1f} m")
    parts.append(d.select("territory", "node_id", "lon", "lat", "is_lake", "source", "hand_mean_m", "ratio", "river_depth_m"))
out = pl.concat(parts)
out.write_parquet(out_path)
v = out["river_depth_m"].to_numpy()
print(f"province : {out.height} troncons, mediane {np.median(v):.1f} m, centiles 10 / 90 {np.quantile(v, 0.1):.1f} / {np.quantile(v, 0.9):.1f} m -> {out_path}")
