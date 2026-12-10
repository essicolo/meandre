"""Jugement d'un ensemble de forçages : rang de l'observation parmi les membres, aux jours mesurés, par configuration, par période et par saison.

Pour un ensemble fiable de m membres, l'observation tombe dans chacun des m + 1 rangs avec la même probabilité. Le tableau donne l'écart absolu moyen des parts de rang à 1/(m + 1), en points de pourcentage, la part de l'observation hors de l'ensemble (attendu 2/(m + 1)), la dispersion relative médiane (écart-type des membres sur leur moyenne) et le score de probabilité continu (CRPS) moyen des débits divisés par le débit moyen observé de la station.

Les périodes jugées sont dans la section `[judge]` d'une recette TOML. Un ensemble porte soit une grille d'erreur de forçage (`sigma`, `tau_days`, `length_km`), soit des étiquettes de configuration (`labels`).

Usage : ensemble_judge.py recette.toml ensemble.npz series.npz out.csv [--stations validation.csv]
"""
import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("recipe")
ap.add_argument("ensemble")
ap.add_argument("series")
ap.add_argument("out")
ap.add_argument("--stations", default="")  # table d'un pli : seules les stations de la colonne « ecartee »
args = ap.parse_args()
jc = tomllib.loads(Path(args.recipe).read_text(encoding="utf-8"))["judge"]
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
    label = str(ze["labels"][c]) if "labels" in ze else f"sigma {float(ze['sigma'][c])}, tau {float(ze['tau_days'][c])} j, {float(ze['length_km'][c])} km"
    for period, (start, end) in jc["periods"].items():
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
            rows.append({"configuration": label, "periode": period, "saison": season, "jours_stations": int(rank.size), "stations": int(np.unique(s_idx).size), "ecart_rangs": round(float(100 * np.abs(share - 1 / (m + 1)).mean()), 2), "hors_ensemble": round(float(100 * (share[0] + share[-1])), 1), "attendu_hors": round(200 / (m + 1), 1), "sous_ensemble": round(float(100 * share[0]), 1), "sur_ensemble": round(float(100 * share[-1]), 1), "dispersion_relative_mediane": round(float(np.median(spread)), 3), "crps": round(float(crps.mean()), 4), "erreur_absolue_deterministe": round(float(np.abs(q_det[t_idx, s_idx] / scale[s_idx] - obs).mean()), 4)})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(args.out, index=False)
