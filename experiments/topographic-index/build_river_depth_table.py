"""Table de la profondeur du lit par tronçon (groundwater.river_depth_table), 2026-11-27.
river_depth_m = hauteur moyenne au-dessus du drainage du réseau de PHYSITEL (build_river_bed_depth.py) × longueur de versant du GRHQ / longueur de versant de PHYSITEL : pour un versant de pente donnée, la hauteur au-dessus du cours d'eau croît comme la longueur de versant ; le rapport ramène la hauteur au réseau détaillé, petits ruisseaux compris. Un tronçon sans longueur finie du GRHQ (aucun cours d'eau du GRHQ autour), ou de longueur PHYSITEL nulle, ou dont la longueur du GRHQ dépasse celle de PHYSITEL (impossible, le GRHQ contient les rivières de PHYSITEL : artefact de mesure sur les petits tronçons, 596 sur 24 309), prend le rapport médian de son territoire.
Usage : python experiments/topographic-index/build_river_depth_table.py <dossier des tables hand-*.parquet> <dossier des bases DuckDB> <longueur-versant-grhq.parquet> <sortie.parquet>"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

hand_dir, base_dir, length_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
key = lambda df: df.with_columns(k=(pl.col("lon").cast(pl.Float64).round(4) * 1e6 + pl.col("lat").cast(pl.Float64).round(4)))
lengths = key(pl.read_parquet(length_path)).select("k", "longueur_versant_grhq_m", "longueur_versant_physitel_m")
parts = []
for f in sorted(hand_dir.glob("hand-*.parquet")):
    t = f.stem[5:]
    c = duckdb.connect(str(base_dir / f"{t}.duckdb"), read_only=True)
    nodes = pl.from_arrow(c.sql("select node_id, lon, lat from nodes where not is_lake").arrow())
    d = key(nodes).join(pl.read_parquet(f), on="node_id").join(lengths, on="k", how="left")
    d = d.with_columns(ratio=pl.when((pl.col("longueur_versant_physitel_m") > 0) & pl.col("longueur_versant_grhq_m").is_finite() & (pl.col("longueur_versant_grhq_m") <= pl.col("longueur_versant_physitel_m"))).then(pl.col("longueur_versant_grhq_m") / pl.col("longueur_versant_physitel_m")).otherwise(None))
    median_ratio = float(d["ratio"].drop_nans().drop_nulls().median())
    d = d.with_columns(river_depth_m=pl.col("hand_mean_m") * pl.col("ratio").fill_nan(None).fill_null(median_ratio))
    v = d["river_depth_m"].to_numpy()
    print(f"{t} : {d.height} troncons, rapport median {median_ratio:.2f}, profondeur du lit mediane {np.median(v):.1f} m, centiles 10 / 90 {np.quantile(v, 0.1):.1f} / {np.quantile(v, 0.9):.1f} m")
    parts.append(d.select("territory", "node_id", "lon", "lat", "hand_mean_m", "ratio", "river_depth_m"))
out = pl.concat(parts)
out.write_parquet(out_path)
v = out["river_depth_m"].to_numpy()
print(f"province : {out.height} troncons, mediane {np.median(v):.1f} m, centiles 10 / 90 {np.quantile(v, 0.1):.1f} / {np.quantile(v, 0.9):.1f} m -> {out_path}")
