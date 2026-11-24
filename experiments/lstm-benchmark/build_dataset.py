"""Jeu de données du LSTM témoin : forçage moyen de bassin, attributs statiques et débits aux 169 stations du modèle provincial.

Le LSTM témoin mesure l'information que contiennent le forçage CaSR brut et les attributs du territoire, sans physique. Il reçoit exactement les entrées de meandre, sur les mêmes stations et les mêmes périodes : 2001-2018 pour l'entraînement, 2019-2021 pour la sélection, 2022-2024 pour l'évaluation.

Forçage : les six variables journalières de meandre (précipitation, température minimale et maximale, rayonnement, vent, pression de vapeur), moyennées sur les tronçons en amont de chaque station, pondérées par leur aire locale. Attributs : moyennes de bassin de la table territoriale, aire de drainage, centre du bassin, et trois indices climatiques calculés sur la seule période d'entraînement. Débits et remarques du CEHQ : passe de référence du modèle du 21 novembre et bases par territoire.

Usage : python experiments/lstm-benchmark/build_dataset.py <sortie.npz>
"""
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ORDER = ["abit", "cnda", "cndb", "cndc", "cndd", "cnde", "gasp", "labi", "mont", "outm", "outv", "sagu", "slno", "slso"]
FORCING = "D:/meandre-data/quebec/cache/forcage-abit-cnda-cndb-cndc-cndd-cnde-gasp-labi-mont-outm-outv-sagu-slno-slso-casr-brut_9132x27834x6.npy"
TERRITORIAL = "D:/meandre-data/quebec/territorial-raw-QC.parquet"
REACH = "C:/Users/parse01/donnees-meandre/modele-2026-11-unifie/reach-quebec-unifie.npz"
FLOWS = "C:/Users/parse01/donnees-meandre/modele-2026-11-unifie/q-quantile2-e24-2001-2024.npz"
FLAGS = ".data/drapeaux-cehq-1124.parquet"
STATIC_COLUMNS = ["mean_slope_pct", "mean_elevation_m", "f_forest", "f_agriculture", "f_urban", "f_wetland", "f_water", "f_sand", "f_silt", "f_clay", "lake_fraction"]
FORCING_NAMES = ["precipitation_mm", "tmin_c", "tmax_c", "radiation", "wind", "vapour_pressure"]

territorial = pl.concat([pl.read_parquet(TERRITORIAL).filter(pl.col("region") == r) for r in ORDER])
reach = np.load(REACH, allow_pickle=True)
src, dst = reach["edge_index"]
n_nodes = territorial.height
assert reach["coords"].shape[0] == n_nodes
# Aire de drainage stockée en log(1 + km²) ; aire locale = aire du tronçon moins celle de ses affluents directs.
area = np.expm1(territorial["drainage_area_km2"].to_numpy().astype(float))
local = area.copy()
np.subtract.at(local, dst, area[src])
local = np.maximum(local, 1e-3)
parents = {}
for a, b in zip(src, dst):
    parents.setdefault(int(b), []).append(int(a))
station_nodes = reach["station_idx"].astype(int)
weights = np.zeros((len(station_nodes), n_nodes), dtype=np.float32)
for k, node in enumerate(station_nodes):
    seen, stack = {int(node)}, [int(node)]
    while stack:
        for p in parents.get(stack.pop(), []):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    ix = np.fromiter(seen, int)
    weights[k, ix] = local[ix] / local[ix].sum()

flows = np.load(FLOWS, allow_pickle=True)
station_ids = list(flows["station_ids"])
assert len(station_ids) == len(station_nodes)
flow_dates = np.array(flows["dates"])
forcing = np.load(FORCING, mmap_mode="r")
all_dates = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-01") + forcing.shape[0]).astype(str)
basin_forcing = np.zeros((forcing.shape[0], len(station_nodes), forcing.shape[2]), dtype=np.float32)
for start in range(0, forcing.shape[0], 365):
    block = np.asarray(forcing[start:start + 365], dtype=np.float32)
    basin_forcing[start:start + 365] = np.einsum("sn,tnv->tsv", weights, block)
print(f"forçage de bassin : {basin_forcing.shape}, du {all_dates[0]} au {all_dates[-1]}")

# Débits observés sur l'axe complet du forçage (NaN avant 2001).
observed = np.full((len(all_dates), len(station_ids)), np.nan, dtype=np.float32)
offset = int(np.searchsorted(all_dates, flow_dates[0]))
assert all_dates[offset] == flow_dates[0]
observed[offset:offset + len(flow_dates)] = flows["q_obs"].astype(np.float32)

# Remarques du CEHQ : 1 reconstitué (R ou E), 0 mesuré, NaN sans remarque.
flags = pl.read_parquet(FLAGS).with_columns(sid=pl.col("terr") + ":" + pl.col("station_id").cast(pl.Utf8), day=pl.col("date").cast(pl.Utf8).str.slice(0, 10)).filter(pl.col("reconstructed").is_not_null())
reconstructed = np.full(observed.shape, np.nan, dtype=np.float32)
day_index = {d: i for i, d in enumerate(all_dates)}
station_index = {s: i for i, s in enumerate(station_ids)}
for sid, day, value in flags.filter(pl.col("sid").is_in(station_ids)).select("sid", "day", "reconstructed").iter_rows():
    i = day_index.get(day)
    if i is not None:
        reconstructed[i, station_index[sid]] = 1.0 if value else 0.0

# Attributs statiques : moyennes de bassin, aire, centre, indices climatiques de la période d'entraînement.
table = territorial.select(STATIC_COLUMNS).to_numpy().astype(np.float64)
static = weights.astype(np.float64) @ table
centre = weights.astype(np.float64) @ reach["coords"].astype(np.float64)
train = (all_dates >= "2001-01-01") & (all_dates <= "2018-12-31")
precip = basin_forcing[train, :, 0]
tmean = 0.5 * (basin_forcing[train, :, 1] + basin_forcing[train, :, 2])
snow_share = (precip * (tmean < 0.0)).sum(0) / precip.sum(0)
static_all = np.column_stack([static, np.log(area[station_nodes]), centre, precip.mean(0), tmean.mean(0), snow_share]).astype(np.float32)
static_names = STATIC_COLUMNS + ["log_area_km2", "lon", "lat", "mean_precipitation_mm", "mean_temperature_c", "snow_share"]
np.savez_compressed(sys.argv[1], dates=all_dates, station_ids=np.array(station_ids, dtype=object), forcing=basin_forcing, forcing_names=np.array(FORCING_NAMES), static=static_all, static_names=np.array(static_names), observed=observed, reconstructed=reconstructed)
print(f"stations : {len(station_ids)} ; jours observés : {int(np.isfinite(observed).sum())} ; jours reconstitués : {int((reconstructed == 1).sum())}, mesurés : {int((reconstructed == 0).sum())}")
print("contrôle : précipitation de bassin moyenne 2001-2018 (mm/j), médiane des stations", f"{np.median(precip.mean(0)):.2f}", "; part de neige", f"{np.median(snow_share):.2f}")
