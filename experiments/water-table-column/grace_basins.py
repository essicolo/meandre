"""Stock d'eau total de GRACE (mascons CSR RL06.3, épaisseur d'eau équivalente, anomalies mensuelles) et équivalent en eau de la neige du forçage, moyennés par bassin jaugé. Usage : grace_basins.py entrees-quebec.npz mascons.nc sortie.npz"""
import sys, numpy as np, pandas as pd, xarray as xr
e = np.load(sys.argv[1], allow_pickle=True)
W = e["basin_weights"].astype(np.float64)
lon, lat = e["node_coords"][:, 0], e["node_coords"][:, 1]
d = xr.open_dataset(sys.argv[2])
print(d.time.attrs)
g = d.lwe_thickness.sel(lat=slice(lat.min() - 1, lat.max() + 1), lon=slice(lon.min() % 360 - 1, lon.max() % 360 + 1)).load()
at = g.sel(lat=xr.DataArray(lat, dims="node"), lon=xr.DataArray(lon % 360, dims="node"), method="nearest").to_numpy()
tws = (at @ W.T) * 10.0
t0 = pd.Timestamp(str(d.time.attrs.get("units", "days since 2002-01-01")).split("since")[1].strip()[:10])
months = (t0 + pd.to_timedelta(d.time.to_numpy(), unit="D")).to_period("M")
swe = (e["swe"] @ W.T).astype(np.float32)
np.savez_compressed(sys.argv[3], station_ids=e["station_ids"], months=np.array([str(m) for m in months], dtype=object), tws_mm=tws.astype(np.float32), dates=e["dates"], swe_mm=swe)
print(tws.shape, "mois", months[0], "à", months[-1], "; écart-type médian par bassin", round(float(np.median(tws.std(0))), 1), "mm ; neige maximale médiane", round(float(np.median(swe.max(0))), 0), "mm")
