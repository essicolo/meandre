"""Entrées moyennes par bassin jaugé de la province pour le banc de la colonne à nappe : apport au sol, ETP de Penman, température, débits observés, et attributs physiques moyens du bassin, pondérés par l'aire des tronçons.

Usage : basin_inputs.py <entrees-quebec.npz> <attributs-quebec.parquet> <sortie.npz>
"""
import sys

import numpy as np
import pandas as pd

e = np.load(sys.argv[1], allow_pickle=True)
attrs = pd.read_parquet(sys.argv[2])
W = e["basin_weights"].astype(np.float64)
area_node = e["area_km2"].astype(np.float64)
inside = (W > 0).astype(np.float64)
area = inside @ area_node
weights = inside * area_node[None, :] / area[:, None]
out = {"apport": (e["apport"] @ W.T).astype(np.float32), "etp": np.clip(e["etp"] @ W.T, 0.0, None).astype(np.float32), "tmean": (e["tmean"] @ W.T).astype(np.float32), "q_obs": e["q_obs"], "dates": e["dates"], "station_ids": e["station_ids"], "area_km2": area, "basin_weights": W.astype(np.float32)}
names = []
values = []
for c in ["slope", "f_sand", "f_silt", "f_clay", "f_forest", "f_agriculture", "f_urban", "f_wetland", "f_water", "lake_fraction", "depth_to_bedrock_m", "hillslope_length_m", "twi_moyenne", "twi_q10", "twi_q50", "twi_q90", "twi_part_sup_10", "twi_part_sup_12", "impervious", "channel_depth_m"]:
    v = attrs[c].to_numpy(dtype=np.float64)
    ok = np.isfinite(v)
    w = weights * ok[None, :]
    mean = (w * np.where(ok, v, 0.0)[None, :]).sum(1) / np.maximum(w.sum(1), 1e-12)
    mean = np.where(w.sum(1) > 0.05, mean, np.nanmedian(v))
    names.append(c)
    values.append(mean)
out["attribute_names"] = np.array(names, dtype=object)
out["attributes"] = np.stack(values, 1)
np.savez_compressed(sys.argv[3], **out)
print(pd.DataFrame(out["attributes"], columns=names).describe().T[["mean", "min", "50%", "max"]].round(3).to_string())
