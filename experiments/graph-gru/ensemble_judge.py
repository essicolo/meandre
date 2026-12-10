"""Jugement d'un ensemble de forçages : rang de l'observation parmi les membres, aux jours mesurés, par configuration, par période et par saison.

Pour un ensemble fiable de m membres, l'observation tombe dans chacun des m + 1 rangs avec la même probabilité. Le tableau donne l'écart absolu moyen des parts de rang à 1/(m + 1), en points de pourcentage, la part de l'observation hors de l'ensemble (attendu 2/(m + 1)), la dispersion relative médiane (écart-type des membres sur leur moyenne) et le score de probabilité continu (CRPS) moyen des débits divisés par le débit moyen observé de la station.

Usage : ensemble_judge.py ensemble.npz series.npz out.csv --periods 2019-01-01:2021-12-31,2022-01-01:2024-12-31 [--stations validation.csv]
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("ensemble")
ap.add_argument("series")
ap.add_argument("out")
ap.add_argument("--periods", default="2019-01-01:2021-12-31,2022-01-01:2024-12-31")
ap.add_argument("--stations", default="")  # table d'un pli : seules les stations de la colonne « ecartee »
args = ap.parse_args()
SEASONS = {"année": tuple(range(1, 13)), "déc-mars": (12, 1, 2, 3), "avr-juin": (4, 5, 6), "juil-nov": (7, 8, 9, 10, 11)}

ze = np.load(args.ensemble, allow_pickle=True)
zs = np.load(args.series, allow_pickle=True)
ids = [str(s) for s in ze["station_ids"]]
cols = [list(map(str, zs["station_ids"])).index(s) for s in ids]
de, ds = pd.DatetimeIndex(ze["dates"]), pd.DatetimeIndex(zs["dates"])
at = ds.get_indexer(de)
assert (at >= 0).all(), "la série ne couvre pas l'ensemble"
q_obs = zs["q_obs"][at][:, cols].astype(np.float64)
q_det = zs["q_sim"][at][:, cols].astype(np.float64)
keep = np.ones(len(ids), bool)
if args.stations:
    keep = pd.read_csv(args.stations, index_col=0)["ecartee"].astype(bool).reindex(ids).fillna(False).to_numpy()
rows = []
for c in range(ze["q_members"].shape[0]):
    qm = ze["q_members"][c].astype(np.float64)  # (membres, jours, stations)
    m = qm.shape[0]
    simulated = np.isfinite(qm).all(0)
    for period in args.periods.split(","):
        start, end = period.split(":")
        window = np.asarray((de >= start) & (de <= end))
        scale = np.nanmean(np.where(window[:, None], q_obs, np.nan), axis=0)
        for season, months in SEASONS.items():
            mask = window[:, None] & np.isin(de.month, months)[:, None] & keep[None, :] & simulated & np.isfinite(q_obs) & np.isfinite(q_det)
            t_idx, s_idx = np.nonzero(mask)
            ens, obs = qm[:, t_idx, s_idx] / scale[s_idx], q_obs[t_idx, s_idx] / scale[s_idx]
            rank = (ens < obs[None, :]).sum(0)
            share = np.bincount(rank, minlength=m + 1) / rank.size
            spread = ens.std(0) / np.maximum(ens.mean(0), 1e-9)
            crps = np.abs(ens - obs[None, :]).mean(0) - 0.5 * np.abs(ens[:, None, :] - ens[None, :, :]).mean((0, 1))
            rows.append({"sigma": float(ze["sigma"][c]), "tau_jours": float(ze["tau_days"][c]), "longueur_km": float(ze["length_km"][c]), "periode": period, "saison": season, "jours_stations": int(rank.size), "stations": int(np.unique(s_idx).size), "ecart_rangs": round(float(100 * np.abs(share - 1 / (m + 1)).mean()), 2), "hors_ensemble": round(float(100 * (share[0] + share[-1])), 1), "attendu_hors": round(200 / (m + 1), 1), "sous_ensemble": round(float(100 * share[0]), 1), "sur_ensemble": round(float(100 * share[-1]), 1), "dispersion_relative_mediane": round(float(np.median(spread)), 3), "crps": round(float(crps.mean()), 4), "erreur_absolue_deterministe": round(float(np.abs(q_det[t_idx, s_idx] / scale[s_idx] - obs).mean()), 4)})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(args.out, index=False)
