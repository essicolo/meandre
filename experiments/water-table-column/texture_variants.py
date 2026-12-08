"""Variantes de texture des entrées par bassin du banc de la colonne à nappe : la table d'origine porte la texture de PHYSITEL lue avec une classe de décalage (52 % des tronçons en sable à 92 %).

Deux sorties, identiques à l'entrée sauf les trois attributs f_sand, f_silt, f_clay :
- `<préfixe>-physitel-corrige.npz` : classes de PHYSITEL relues avec le bon indice (table territoriale corrigée du 2026-11-17) ;
- `<préfixe>-siigsol.npz` : texture SIIGSOL à 100 m (moyenne des coordonnées ilr des six tranches de 0 à 200 cm, pondérée par leur épaisseur), repli sur PHYSITEL corrigé pour les tronçons couverts à moins de `--min-coverage`.
Moyenne par bassin pondérée par l'aire des tronçons, comme `basin_inputs.py`.
Usage : texture_variants.py <bassins.npz> <attributs.parquet> <territorial-corrige.parquet> <siigsol-troncons.parquet> <préfixe de sortie> [--min-coverage 0.5]
"""
import argparse

import numpy as np
import nuee
import pandas as pd

BANDS_CM = {"0_5cm": 5.0, "5_15cm": 10.0, "15_30cm": 15.0, "30_60cm": 30.0, "60_100cm": 40.0, "100_200cm": 100.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("basins")
    ap.add_argument("attributes")
    ap.add_argument("corrected")
    ap.add_argument("siigsol")
    ap.add_argument("out")
    ap.add_argument("--min-coverage", type=float, default=0.5)
    a = ap.parse_args()
    z = dict(np.load(a.basins, allow_pickle=True))
    nodes = pd.read_parquet(a.attributes)[["territory", "node_id", "area_km2", "f_sand", "f_silt", "f_clay"]]
    raw = pd.read_parquet(a.corrected)
    raw["node_id"] = raw.groupby("region").cumcount() + 1
    fixed = nodes[["territory", "node_id"]].merge(raw[["region", "node_id", "f_sand", "f_silt", "f_clay"]], left_on=["territory", "node_id"], right_on=["region", "node_id"], how="left")
    assert len(fixed) == len(nodes) and fixed.f_sand.notna().all()
    physitel = fixed[["f_sand", "f_silt", "f_clay"]].to_numpy(float)
    s = pd.read_parquet(a.siigsol)
    s = nodes[["territory", "node_id"]].merge(s, left_on=["territory", "node_id"], right_on=["region", "troncon"], how="left")
    assert len(s) == len(nodes)
    weight = np.stack([np.where(s[f"texture_ilr_1_{b}"].notna(), cm, 0.0) for b, cm in BANDS_CM.items()], 1)
    z1 = np.nansum(np.stack([s[f"texture_ilr_1_{b}"].to_numpy(float) for b in BANDS_CM], 1) * weight, 1) / np.maximum(weight.sum(1), 1e-12)
    z2 = np.nansum(np.stack([s[f"texture_ilr_2_{b}"].to_numpy(float) for b in BANDS_CM], 1) * weight, 1) / np.maximum(weight.sum(1), 1e-12)
    coverage = s["couv_texture_ilr_1_30_60cm"].fillna(0.0).to_numpy(float)
    ok = (weight.sum(1) > 0) & (coverage >= a.min_coverage)
    siigsol = physitel.copy()
    siigsol[ok] = np.asarray(nuee.ilr_inv(np.stack([z1[ok], z2[ok]], 1)))
    w = (z["basin_weights"] > 0).astype(float) * nodes.area_km2.to_numpy(float)[None, :]
    w = w / w.sum(1, keepdims=True)
    names = [str(n) for n in z["attribute_names"]]
    cols = [names.index(c) for c in ("f_sand", "f_silt", "f_clay")]
    before = z["attributes"][:, cols].copy()
    print(f"tronçons : {len(nodes)} ; SIIGSOL retenu sur {int(ok.sum())} ({ok.mean():.0%}), repli PHYSITEL corrigé ailleurs")
    print(f"part d'aire des bassins couverte par SIIGSOL, quantiles 10, 50, 90 % : {np.round(np.quantile(w @ ok.astype(float), [0.1, 0.5, 0.9]), 2)}")
    for label, parts in (("physitel-corrige", physitel), ("siigsol", siigsol)):
        out = dict(z)
        attrs = z["attributes"].copy()
        attrs[:, cols] = w @ parts
        out["attributes"] = attrs
        np.savez_compressed(f"{a.out}-{label}.npz", **out)
        q = np.quantile(attrs[:, cols], [0.1, 0.5, 0.9], axis=0)
        print(f"{label} : sable 10/50/90 % {np.round(q[:, 0], 2)} ; argile {np.round(q[:, 2], 2)} (table d'origine : sable {np.round(np.quantile(before[:, 0], [0.1, 0.5, 0.9]), 2)}, argile {np.round(np.quantile(before[:, 2], [0.1, 0.5, 0.9]), 2)})")
        ids = np.array([str(v) for v in z["station_ids"]])
        for t in sorted({i.split(":")[0] for i in ids}):
            m = np.char.startswith(ids, t + ":")
            print(f"  {t} ({int(m.sum())} bassins) : sable médian {np.median(attrs[m, cols[0]]):.2f} (origine {np.median(before[m, 0]):.2f}), argile {np.median(attrs[m, cols[2]]):.2f} (origine {np.median(before[m, 2]):.2f})")


if __name__ == "__main__":
    main()
