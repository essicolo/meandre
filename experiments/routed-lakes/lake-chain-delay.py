"""Retard que le routage « operator-lagged » ajoute à chaque station : un jour par lac routé traversé.

Dans ce mode, chaque lac routé relâche selon son stock de la veille : l'eau qui entre un jour n'en sort au plus
tôt que le lendemain, quel que soit le temps de séjour du lac. Pour chaque station, compte les lacs routés entre
chaque tronçon amont et la station, et en tire le retard moyen de l'eau du bassin (pondéré par l'aire locale des
tronçons) et le retard du chemin le plus chargé.

Usage : python lake-chain-delay.py <dossier des bases DuckDB> <sortie .parquet>
"""
import glob
import os
import sys

import duckdb
import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
base_dir, out_path = sys.argv[1:3]
rows = []
for path in sorted(glob.glob(f"{base_dir}/*.duckdb")):
    region = os.path.basename(path)[:-7]
    c = duckdb.connect(path, read_only=True)
    nodes = c.execute("select n.node_idx, n.is_lake, t.area_km2_local from nodes n join territorial t using (node_idx) order by n.node_idx").pl()
    edges = c.execute("select src, dst from edges").pl()
    stations = c.execute("select station_id, node_idx from stations").pl()
    n = nodes.height
    down = np.full(n, -1)
    down[edges["src"].to_numpy()] = edges["dst"].to_numpy()
    is_lake = nodes["is_lake"].to_numpy().astype(bool)
    area = nodes["area_km2_local"].to_numpy()
    for station, target in stations.iter_rows():
        # Lacs traversés de chaque tronçon jusqu'à la station, le lac de départ compris ; −1 hors du bassin.
        lakes_to_station = np.full(n, -1)
        lakes_to_station[target] = int(is_lake[target])
        for i in range(n):
            path_nodes, j = [], i
            while j != -1 and lakes_to_station[j] < 0:
                path_nodes.append(j)
                j = down[j]
            if j == -1:
                continue
            count = lakes_to_station[j]
            for k in reversed(path_nodes):
                count += int(is_lake[k])
                lakes_to_station[k] = count
        inside = lakes_to_station >= 0
        rows.append(dict(region=region, station=station, reaches=int(inside.sum()), routed_lakes=int((inside & is_lake).sum()), mean_delay_days=float((lakes_to_station[inside] * area[inside]).sum() / area[inside].sum()), max_delay_days=int(lakes_to_station[inside].max())))
d = pl.DataFrame(rows)
d.write_parquet(out_path)
print(f"{d.height} stations, {d['region'].n_unique()} territoires")
print(f"retard moyen de l'eau du bassin : médiane {d['mean_delay_days'].median():.1f} j, 75e centile {d['mean_delay_days'].quantile(0.75):.1f} j, 90e centile {d['mean_delay_days'].quantile(0.9):.1f} j, maximum {d['mean_delay_days'].max():.1f} j")
print(f"stations dont l'eau est retardée de plus d'un jour en moyenne : {(d['mean_delay_days'] > 1).sum()} ; de plus de trois jours : {(d['mean_delay_days'] > 3).sum()} ; de plus de sept jours : {(d['mean_delay_days'] > 7).sum()}")
print(f"chemin le plus chargé : médiane {d['max_delay_days'].median():.0f} lacs, maximum {d['max_delay_days'].max()} lacs")
pl.Config.set_tbl_rows(20)
print(d.group_by("region").agg(stations=pl.len(), mean_delay_days=pl.col("mean_delay_days").median().round(1), max_chain=pl.col("max_delay_days").max()).sort("region"))
