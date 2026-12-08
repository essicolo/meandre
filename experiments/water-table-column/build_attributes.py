"""Table des attributs physiques par tronçon de la province, dans l'ordre des tronçons de la sonde des entrées (`probe.column_inputs`, passe --region quebec), pour la colonne à nappe.

Appariement : les coordonnées de chaque tronçon de la sonde sont retrouvées exactement dans les tables par tronçon (écart nul, vérifié le 2026-12-07) ; la table territoriale brute de PHYSITEL suit, par territoire, l'ordre des node_id.
Colonnes : territoire, node_id, lon, lat, aire locale (km²), pente (fraction), fractions de sable, limon, argile, couverts (forêt, agriculture, urbain, milieux humides, eau), part de lac, profondeur du roc (m, médiane des cellules), longueur de versant du GRHQ (m), indice topographique du LiDAR (moyenne, 10e, 50e, 90e centiles, parts au-dessus de 10 et 12, avec leur couverture), part imperméable du bâti, aire drainée (km², `drainage_area_km2` de la table brute, stockée en log1p) et profondeur du chenal à pleins bords d = 0,26 A^0,287 (m), relation de la division physiographique des Appalaches de Bieger et al. (2015, JAWRA 51(3), tableau 3 ; aires de 0,2 à 2 435 km², au-delà l'aire est plafonnée).
Usage : build_attributes.py <entrees-quebec.npz> <sortie.parquet>
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

A = "D:/meandre-data/derives/auxiliaires/"
e = np.load(sys.argv[1], allow_pickle=True)
coords = e["node_coords"]
rock = pd.read_parquet(A + "profondeur-roc-troncons-20261201.parquet")
dist, idx = cKDTree(rock[["lon", "lat"]].to_numpy()).query(coords)
assert dist.max() < 1e-4 and len(set(idx)) == len(idx)
t = rock.iloc[idx][["territory", "node_id", "lon", "lat", "is_lake", "depth_to_bedrock_median_m"]].reset_index(drop=True).rename(columns={"depth_to_bedrock_median_m": "depth_to_bedrock_m"})
t["area_km2"] = e["area_km2"]
raw = pd.read_parquet("D:/meandre-data/quebec/territorial-raw-QC.parquet")
raw["node_id"] = raw.groupby("region").cumcount() + 1
cols = ["drainage_area_km2", "mean_slope_pct", "f_forest", "f_agriculture", "f_urban", "f_wetland", "f_water", "f_sand", "f_silt", "f_clay", "lake_fraction"]
t = t.merge(raw[["region", "node_id"] + cols], left_on=["territory", "node_id"], right_on=["region", "node_id"], how="left").drop(columns="region")
t["slope"] = t.pop("mean_slope_pct") / 100.0
t["drainage_area_km2"] = np.expm1(t["drainage_area_km2"])
t["channel_depth_m"] = 0.26 * np.minimum(t["drainage_area_km2"], 2435.0) ** 0.287
grhq = pd.read_parquet(A + "longueur-versant-grhq-20261201.parquet")[["territoire", "node_id", "longueur_versant_grhq_m"]]
t = t.merge(grhq, left_on=["territory", "node_id"], right_on=["territoire", "node_id"], how="left").drop(columns="territoire").rename(columns={"longueur_versant_grhq_m": "hillslope_length_m"})
twi = pd.read_parquet(A + "humidite-lidar-troncons.parquet")
keep = ["twi_moyenne", "twi_q10", "twi_q50", "twi_q90", "twi_part_sup_10", "twi_part_sup_12", "couv_twi_moyenne"]
t = t.merge(twi[["region", "troncon"] + keep], left_on=["territory", "node_id"], right_on=["region", "troncon"], how="left").drop(columns=["region", "troncon"])
imp = pd.read_parquet(A + "impermeable-worldcover-troncons.parquet")
t = t.merge(imp, on=["territory", "node_id"], how="left")
assert len(t) == len(coords) and np.allclose(t[["lon", "lat"]].to_numpy(), coords, atol=1e-4)
print(t.describe().T[["count", "mean", "50%", "min", "max"]].round(3).to_string())
t.to_parquet(sys.argv[2], index=False)
