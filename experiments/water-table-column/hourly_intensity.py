"""Intensité horaire de la pluie par bassin jaugé, pour la cible du partage de la pluie d'été : maximum horaire et total de chaque jour, moyenne de bassin.

Source : précipitation horaire de CaSR 3.2 (`CaSR_v3.2_A_PR0_SFC`, analyse CaPA de 24 h désagrégée à l'heure, mètres par heure), tuiles de 35 x 35 mailles. Chaque tronçon prend la maille la plus proche (coordonnées géographiques, cos de la latitude) ; la série horaire d'un bassin est la moyenne de ses tronçons pondérée par leur aire. Le jour est le jour civil à l'heure normale de l'Est (UTC - 5 h), l'heure estampillée étant la fin du cumul.
Sortie npz : dates, station_ids, max_hourly_mm (jours, bassins), daily_mm, hour_of_max.
Usage : hourly_intensity.py <bassins.npz> <attributs.parquet> <dossier CaSR> <sortie.npz>
"""
import glob
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

VAR = "CaSR_v3.2_A_PR0_SFC"


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    nodes = pd.read_parquet(sys.argv[2])[["lon", "lat", "area_km2"]]
    w = (z["basin_weights"] > 0).astype(float) * nodes.area_km2.to_numpy(float)[None, :]
    w = w / w.sum(1, keepdims=True)
    files = sorted(glob.glob(f"{sys.argv[3]}/{VAR}_*.nc"))
    tiles = sorted({f.split("SFC_")[1].rsplit("_", 1)[0] for f in files})
    lon, lat, tile_of, cell_of = [], [], [], []
    for k, t in enumerate(tiles):
        with xr.open_dataset(next(f for f in files if t in f)) as d:
            lo = d.lon.values.ravel()
            lon.append(np.where(lo > 180, lo - 360, lo))
            lat.append(d.lat.values.ravel())
            tile_of.append(np.full(lo.size, k))
            cell_of.append(np.arange(lo.size))
    lon, lat, tile_of, cell_of = map(np.concatenate, (lon, lat, tile_of, cell_of))
    c = np.cos(np.radians(48.0))
    dist, idx = cKDTree(np.c_[lon * c, lat]).query(np.c_[nodes.lon.to_numpy() * c, nodes.lat.to_numpy()])
    print(f"{len(tiles)} tuiles, {len(files)} fichiers ; distance tronçon-maille médiane {np.median(dist) * 111:.1f} km, maximum {dist.max() * 111:.1f} km", flush=True)
    series = {}
    for k, t in enumerate(tiles):
        used = np.flatnonzero(tile_of[idx] == k)
        if used.size == 0:
            continue
        m = np.zeros((w.shape[0], int((tile_of == k).sum())))
        np.add.at(m.T, cell_of[idx[used]], w[:, used].T)
        for f in sorted(x for x in files if t in x):
            with xr.open_dataset(f) as d:
                p = np.nan_to_num(d[VAR].values.reshape(d.sizes["time"], -1)) * 1000.0
                s = pd.DataFrame(p @ m.T, index=pd.DatetimeIndex(d.time.values))
            period = f.rsplit("_", 1)[1]
            series[period] = s if period not in series else series[period].add(s, fill_value=0.0)
        print(f"tuile {t} : {used.size} tronçons", flush=True)
    h = pd.concat([series[p] for p in sorted(series)]).sort_index()
    h = h[~h.index.duplicated()]
    day = (h.index - pd.Timedelta(hours=6)).normalize()
    g = h.groupby(day)
    dates = pd.DatetimeIndex(z["dates"])
    mx = g.max().reindex(dates)
    np.savez_compressed(sys.argv[4], dates=z["dates"], station_ids=z["station_ids"], max_hourly_mm=mx.to_numpy(np.float32), daily_mm=g.sum().reindex(dates).to_numpy(np.float32), hour_of_max=g.apply(lambda x: pd.Series(np.argmax(x.to_numpy(), 0))).reindex(dates).to_numpy(np.float32))
    summer = np.isin(dates.month, [6, 7, 8, 9])
    a, dly = z["apport"][summer], g.sum().reindex(dates).to_numpy()[summer]
    for lag in (-1, 0, 1):
        x, y = (a[1:], dly[:-1]) if lag == -1 else (a, dly) if lag == 0 else (a[:-1], dly[1:])
        ok = np.isfinite(x) & np.isfinite(y)
        print(f"corrélation de juin à septembre entre l'apport au sol du banc et le total horaire, décalage {lag:+d} jour : {np.corrcoef(x[ok], y[ok])[0, 1]:.3f}")
    print(f"total annuel moyen : horaire {np.nanmean(g.sum().reindex(dates).to_numpy()) * 365.25:.0f} mm, apport du banc {np.nanmean(z['apport']) * 365.25:.0f} mm")


if __name__ == "__main__":
    main()
