"""Séries journalières de profondeur de nappe des puits libres non influencés couplés à une station (cibles-couples.csv), alignées sur les dates des entrées par bassin. Usage : build_wells.py bassins.npz cibles-couples.csv sortie.npz"""
import sys, numpy as np, pandas as pd
B = np.load(sys.argv[1], allow_pickle=True)
dates = pd.DatetimeIndex(B["dates"])
c = pd.read_csv(sys.argv[2], dtype={"puits": str})
lv = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-niveaux-journaliers.parquet", columns=["puits", "date", "niveau_m"])
lv["date"] = pd.to_datetime(lv.date)
depth = np.full((len(dates), len(c)), np.nan, np.float32)
for j, w in enumerate(c.puits):
    s = lv[lv.puits == w].groupby("date").niveau_m.mean()
    depth[:, j] = s.reindex(dates).to_numpy()
np.savez_compressed(sys.argv[3], dates=B["dates"], wells=c.puits.to_numpy(dtype=object), stations=c.station.to_numpy(dtype=object), depth_m=depth)
print(len(c), "couples ; jours valides par puits, médiane", int(np.median(np.isfinite(depth).sum(0))), "; 2011-2016 :", int(np.median(np.isfinite(depth[(dates.year >= 2011) & (dates.year <= 2016)]).sum(0))))
