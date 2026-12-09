"""ETR journalière d'ECOSTRESS (L3T JET, ETdaily) moyennée par bassin jaugé sur les jours de passage : moyenne des tronçons mesurés pondérée par les poids du bassin, gardée si les tronçons mesurés couvrent au moins la moitié de l'aire du bassin. Usage : ecostress_basins.py entrees-quebec.npz ecostress_reach_daily.parquet sortie.npz"""
import sys, duckdb, numpy as np, pandas as pd
TERR = ["abit", "cnda", "cndb", "cndc", "cndd", "cnde", "gasp", "labi", "mont", "outm", "outv", "sagu", "slno", "slso"]
n = [duckdb.connect(f"D:/meandre-data/quebec/{t}.duckdb", read_only=True).execute("select count(*) from nodes").fetchone()[0] for t in TERR]
off = dict(zip(TERR, np.cumsum([0] + n[:-1])))
e = np.load(sys.argv[1], allow_pickle=True)
W = e["basin_weights"].astype(np.float64) * e["area_km2"][None, :]
d = pd.read_parquet(sys.argv[2])
d["node"] = [off[t] + i for t, i in zip(d.territory, d.node_idx)]
d = d.groupby(["date", "node"]).et.mean().reset_index()
dates = pd.DatetimeIndex(e["dates"])
days = sorted(d.date.unique())
et = np.full((len(dates), W.shape[0]), np.nan, np.float32)
index = {t: i for i, t in enumerate(dates)}
for day, g in d.groupby("date"):
    t = index.get(pd.Timestamp(day))
    if t is None:
        continue
    v = np.zeros(W.shape[1]); m = np.zeros(W.shape[1])
    v[g.node.to_numpy()] = g.et.to_numpy(); m[g.node.to_numpy()] = 1.0
    cover = (W * m[None, :]).sum(1) / W.sum(1)
    ok = cover >= 0.5
    et[t, ok] = ((W * (v * m)[None, :]).sum(1)[ok] / (W * m[None, :]).sum(1)[ok])
good = np.isfinite(et).sum(0)
np.savez_compressed(sys.argv[3], dates=e["dates"], station_ids=e["station_ids"], et_mm=et)
print(len(days), "jours de passage ;", int((good >= 10).sum()), "bassins avec au moins 10 jours :", [str(s) for s, g in zip(e["station_ids"], good) if g >= 10])
