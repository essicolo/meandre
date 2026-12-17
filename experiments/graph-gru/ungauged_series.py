"""Séries cohérentes pour un tronçon non jaugé, éprouvées sur les stations écartées du pli : enveloppe d'une station jamais vue, scores empruntés à la station jaugée la plus proche.

La table des plis est soit la validation d'un pli (`validation.csv`, colonne `ecartee` : les stations écartées sont jugées, les autres sont donneuses), soit la table de `seed_fold_ensemble.py` (`plis.csv`, colonnes `station` et `pli` : toutes les stations sont jugées, et la donneuse d'une station est la plus proche d'un autre pli, entraînée par le modèle qui l'a écartée). Chaque station écartée est simulée par le modèle du pli, qui ne l'a jamais vue, et son enveloppe vient de la tête ajustée sur les stations écartées (`seasonal_quantile_head.py --mode unseen`, appliquée à la série du pli). Les scores normaux des débits observés (`envelope_scores.py`) viennent de l'enveloppe du modèle livré aux stations jaugées. Générateurs, pour chaque année de `target_years`, un membre par année de `source_years` sauf l'année jugée (réordonnancement de Schaake, score manquant pris à une autre année source, sinon tiré indépendant) :
- `borrowed` : la station écartée prend les scores de la station non écartée la plus proche, dans son enveloppe de station jamais vue ; c'est le cas d'un tronçon non jaugé ;
- `own_scores` : la station écartée prend ses propres scores du modèle livré, dans la même enveloppe ; écart à `borrowed` = coût de l'emprunt ;
- `independent` : scores indépendants d'un jour et d'une station à l'autre, même enveloppe ;
- `gauged_reference` : la même station vue comme jaugée, enveloppe et débit simulé du modèle livré, ses propres scores ;
- `borrowed_seeds`, si plusieurs séries du pli sont données (entraînements du même modèle à graines différentes, chacune avec l'enveloppe de la même tête) : comme `borrowed`, mais le membre k prend la simulation et l'enveloppe de la graine k modulo leur nombre, ce qui ajoute l'erreur propre à la station que la graine fait varier.
Les quatre premiers générateurs emploient la première série du pli.
Jugement comme `coherent_series.py` : rang du minimum estival sur 7 jours et du maximum annuel observés parmi les membres, CRPS et erreur du débit simulé, divisés par le débit moyen observé de `scale_years`.

Usage : ungauged_series.py recette.toml quantiles-jaugees.npz plis.csv|validation.csv racine-donnees out_dir quantiles-pli.npz [quantiles-pli-graine.npz ...]
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from envelope_scores import Envelope, crps, q7min, rank_summary

rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["ungauged"]
z_gauged = np.load(sys.argv[2], allow_pickle=True)
z_folds = [np.load(f, allow_pickle=True) for f in sys.argv[6:]]
z_fold = z_folds[0]
data_root = Path(sys.argv[4])
out = Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(rc["seed"])
ids = [str(s) for s in z_gauged["station_ids"]]
for z_ in z_folds:
    assert [str(s) for s in z_["station_ids"]] == ids and np.array_equal(z_["dates"], z_fold["dates"])
g_dates, f_dates = pd.DatetimeIndex(z_gauged["dates"]), pd.DatetimeIndex(z_fold["dates"])
gauged, folds = Envelope(z_gauged), [Envelope(z_) for z_ in z_folds]
fold = folds[0]
fold_table = pd.read_csv(sys.argv[3])
if "pli" in fold_table.columns:
    assert fold_table["station"].tolist() == ids
    fold_of = fold_table["pli"].to_numpy()
else:
    fold_of = np.where(fold_table.set_index(fold_table.columns[0])["ecartee"].astype(bool).reindex(ids).to_numpy(), 0, -1)
h_idx = np.flatnonzero(fold_of >= 0)
print(f"{len(h_idx)} stations jugées dans {len(np.unique(fold_of[h_idx]))} plis")

score = gauged.obs_scores()
print(f"Scores bornés à ±{rc['score_clip']} : {int((np.abs(score) > rc['score_clip']).sum())} jours-stations sur {int(np.isfinite(score).sum())}")
score = np.clip(score, -rc["score_clip"], rc["score_clip"])

graph = np.load(data_root / "graph.npz")
stations = np.load(data_root / "stations.npz", allow_pickle=True)
assert [str(s_) for s_ in stations["station_ids"]] == ids
lon, lat = graph["lon"][stations["station_idx"]], graph["lat"][stations["station_idx"]]
dist_km = 6371.0 * np.hypot(np.radians(lon[None, :] - lon[:, None]) * np.cos(np.radians(0.5 * (lat[:, None] + lat[None, :]))), np.radians(lat[None, :] - lat[:, None]))
# Donneuse : la station la plus proche d'un autre pli (pour une validation de pli unique, une station non écartée).
donor = np.argmin(np.where(fold_of[h_idx][:, None] == fold_of[None, :], np.inf, dist_km[h_idx]), axis=1)
donor_km = dist_km[h_idx, donor]
print(f"Distance à la station donneuse : médiane {np.median(donor_km):.1f} km, quartiles {np.percentile(donor_km, 25):.1f} et {np.percentile(donor_km, 75):.1f} km, maximum {donor_km.max():.1f} km")
pd.DataFrame({"station": [ids[k] for k in h_idx], "donneuse": [ids[k] for k in donor], "distance_km": donor_km.round(1)}).to_csv(out / "donneuses.csv", index=False)

g_doy = np.minimum(g_dates.dayofyear.to_numpy(), 365)
scale_mask = np.isin(g_dates.year, np.arange(rc["scale_years"][0], rc["scale_years"][1] + 1))
scale = np.nanmean(np.where(scale_mask[:, None], gauged.obs, np.nan), axis=0)


def source_scores(years, t_doy, cols):
    """Scores des années `years` aux jours de l'année `t_doy` et aux stations `cols`, (années, jours, stations)."""
    src = np.full((len(years), len(t_doy), len(cols)), np.nan)
    for k, y in enumerate(years):
        y_rows = np.flatnonzero(g_dates.year == y)
        at = {d_: r_ for d_, r_ in zip(g_doy[y_rows], y_rows)}
        src[k] = score[[at.get(d_, y_rows[-1]) for d_ in t_doy]][:, cols]
    return src


def fill_missing(src):
    """Score manquant pris à une autre année source tirée au hasard, sinon tiré indépendant."""
    filled = src.copy()
    for k in range(len(src)):
        miss = np.isnan(filled[k])
        if miss.any():
            other = rng.integers(0, len(src), size=miss.sum())
            pick = src[other, np.nonzero(miss)[0], np.nonzero(miss)[1]]
            filled[k][miss] = np.where(np.isnan(pick), rng.standard_normal(miss.sum()), pick)
    return filled


summer_months = rc["summer_months"]
rows = []
for year in range(rc["target_years"][0], rc["target_years"][1] + 1):
    gr, fr = np.flatnonzero(g_dates.year == year), np.flatnonzero(f_dates.year == year)
    assert np.array_equal(g_dates[gr], f_dates[fr]), f"{year} : jours différents dans les deux enveloppes"
    t_doy = g_doy[gr]
    years = [y for y in range(rc["source_years"][0], rc["source_years"][1] + 1) if y != year]
    members = {
        "borrowed": (fold.to_flow(fill_missing(source_scores(years, t_doy, donor)), fr, h_idx), fold.sim[fr][:, h_idx]),
        "own_scores": (fold.to_flow(fill_missing(source_scores(years, t_doy, h_idx)), fr, h_idx), fold.sim[fr][:, h_idx]),
        "independent": (fold.to_flow(rng.standard_normal((len(years), len(fr), len(h_idx))), fr, h_idx), fold.sim[fr][:, h_idx]),
        "gauged_reference": (gauged.to_flow(fill_missing(source_scores(years, t_doy, h_idx)), gr, h_idx), gauged.sim[gr][:, h_idx]),
    }
    if len(folds) > 1:
        borrowed = fill_missing(source_scores(years, t_doy, donor))
        ens = np.stack([folds[k % len(folds)].to_flow(borrowed[k:k + 1], fr, h_idx)[0] for k in range(len(years))])
        members["borrowed_seeds"] = (ens, fold.sim[fr][:, h_idx])
    o = gauged.obs[gr][:, h_idx]
    s_mask = np.isin(g_dates[gr].month, summer_months)
    summer_ok = np.isfinite(o[s_mask]).mean(0) >= rc["min_summer_share"]
    year_ok = np.isfinite(o).mean(0) >= rc["min_year_share"]
    obs_q7 = q7min(o, s_mask)
    obs_max = np.nanmax(np.where(np.isfinite(o), o, -np.inf), axis=0)
    for name, (ens, det) in members.items():
        for quantity, ens_value, obs_value, det_value, keep in (("minimum estival sur 7 jours", q7min(ens, s_mask), obs_q7, q7min(det, s_mask), summer_ok & np.isfinite(obs_q7)), ("maximum annuel", ens.max(axis=1), obs_max, det.max(axis=0), year_ok)):
            for j in np.flatnonzero(keep & np.isfinite(scale[h_idx])):
                s = h_idx[j]
                e, y_ = ens_value[:, j] / scale[s], obs_value[j] / scale[s]
                rows.append({"generateur": name, "grandeur": quantity, "annee": year, "station": ids[s], "rang": int((e < y_).sum()), "membres": len(e), "crps": crps(e, y_), "deterministe": abs(det_value[j] / scale[s] - y_)})
table = pd.DataFrame(rows)
table.to_csv(out / "rangs.csv", index=False)
summary = pd.DataFrame(rank_summary(table))
print(f"Rang de l'observé parmi les membres aux stations écartées, années {rc['target_years'][0]}-{rc['target_years'][1]}")
print(summary.to_string(index=False))
summary.to_csv(out / "jugement.csv", index=False)
