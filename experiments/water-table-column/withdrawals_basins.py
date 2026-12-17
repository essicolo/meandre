"""Prélèvements et rejets d'io-eau (débits nets mensuels en m³/s ; négatif = eau retirée, positif = eau rendue) ramenés aux bassins jaugés : chaque site est rattaché au tronçon le plus proche (à moins de 10 km), puis sommé sur les tronçons de chaque bassin. Sorties journalières en mm/j sur l'aire du bassin : pompage souterrain (retiré de la zone saturée, positif) et apport net de surface (ajouté au débit, signé). Usage : withdrawals_basins.py entrees-quebec.npz io-eau-meandre.parquet sortie.npz"""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
e = np.load(sys.argv[1], allow_pickle=True)
W = (e["basin_weights"] > 0).astype(np.float64)
area = W @ e["area_km2"]
xy = e["node_coords"]
tree = cKDTree(np.c_[xy[:, 0] * np.cos(np.deg2rad(xy[:, 1])), xy[:, 1]])
d = pd.read_parquet(sys.argv[2])
d["date"] = pd.to_datetime(d.date)
dist, node = tree.query(np.c_[d.lon * np.cos(np.deg2rad(d.lat)), d.lat])
d["node"] = node
d = d[dist * 111.0 <= 10.0]
dates = pd.DatetimeIndex(e["dates"])
months = dates.to_period("M")
out = {}
for name, sel in (("gw", d.source == "Souterrain"), ("surface", d.source != "Souterrain")):
    g = d[sel].groupby([d.date.dt.to_period("M"), "node"]).net_withdrawal.sum().reset_index()
    per = sorted(g.date.unique())
    M = np.zeros((len(per), len(xy)))
    row = {p: i for i, p in enumerate(per)}
    M[[row[p] for p in g.date], g.node.to_numpy()] = g.net_withdrawal.to_numpy()
    basin = M @ W.T * 86400.0 / (area[None, :] * 1000.0)  # m³/s vers mm/j sur l'aire du bassin
    idx = pd.PeriodIndex(per, freq="M")
    daily = pd.DataFrame(basin, index=idx).reindex(months).to_numpy().copy()
    first = idx.min()
    clim = pd.DataFrame(basin, index=idx).groupby(idx.month).mean()
    before = months < first
    daily[before] = clim.reindex(months[before].month).to_numpy()  # avant 2001 : moyenne mensuelle de 2001-2024
    daily = np.nan_to_num(daily)
    out[name] = daily.astype(np.float32)
pump = np.clip(-out["gw"], 0.0, None)
np.savez_compressed(sys.argv[3], dates=e["dates"], station_ids=e["station_ids"], gw_pumping_mm=pump, surface_net_mm=out["surface"])
q = np.nanmean(e["q_obs"], 0) * 86400.0 / (area * 1000.0)
ratio = pump.mean(0) / q
print(f"pompage souterrain : médiane {np.median(pump.mean(0)):.4f} mm/j ; part du débit moyen observé, médiane {np.nanmedian(ratio):.4f}, 90e centile {np.nanquantile(ratio, 0.9):.4f}, maximum {np.nanmax(ratio):.3f} ({e['station_ids'][np.nanargmax(ratio)]})")
summer = np.isin(dates.month, [7, 8, 9])
qs = np.nanmean(e["q_obs"][summer], 0) * 86400.0 / (area * 1000.0)
rs = pump[summer].mean(0) / qs
print(f"part du débit d'été (juillet à septembre) : médiane {np.nanmedian(rs):.4f}, 90e centile {np.nanquantile(rs, 0.9):.4f}, stations au-dessus de 5 % : {int((rs > 0.05).sum())}")
print(f"apport net de surface : médiane {np.median(out['surface'].mean(0)):+.4f} mm/j")
