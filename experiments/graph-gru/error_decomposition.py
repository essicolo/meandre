"""Décomposition de l'erreur du débit simulé par le modèle de graphe, et décentrement attendu d'une enveloppe fiable jugée sur quelques années.

Erreur : r = log(observé / simulé) aux jours mesurés où les deux débits sont positifs. Elle se sépare en quatre parts additives, de variances données en fraction de la variance totale :
- province-année : moyenne sur les stations de l'erreur moyenne annuelle de chaque station, commune à toute la province pour une année ;
- station : biais permanent de la station, moyenne sur les années de son erreur annuelle moins la part province-année ;
- station-année : reste de l'erreur annuelle d'une station ;
- jour : écart de l'erreur du jour à l'erreur annuelle de sa station.
Seules les années-stations d'au moins `min_days_per_year` jours mesurés entrent dans les moyennes annuelles. La décomposition est faite séparément sur les années d'entraînement et sur les années hors entraînement.

Décentrement attendu : chaque erreur reçoit son rang dans la loi empirique de toutes les erreurs des années de référence (`reference_years`), par saison, ce qui imite une enveloppe fiable en moyenne sur ces années. Pour chaque fenêtre glissante de `window_years` années, on calcule comme pour la tête la part des observations dans les huit intervalles délimités par les quantiles 0,05, 0,10, 0,25, 0,5, 0,75, 0,90 et 0,95, l'écart absolu moyen à l'attendu et la part sous la médiane. La dispersion de ces grandeurs d'une fenêtre à l'autre est celle qu'une enveloppe fiable montrerait du seul fait des années tirées.

Usage : error_decomposition.py recette.toml series.npz out_dir
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

recipe = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["decomposition"]
z = np.load(sys.argv[2], allow_pickle=True)
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
d = pd.DatetimeIndex(z["dates"])
obs, sim = z["q_obs"].astype(np.float64), z["q_sim"].astype(np.float64)
ok = np.isfinite(obs) & np.isfinite(sim) & (obs > 0) & (sim > 0)
r = np.where(ok, np.log(np.where(ok, obs, 1.0) / np.where(ok, sim, 1.0)), np.nan)
years = d.year.to_numpy()
season_of_month = {m: name for name, months in recipe["seasons"].items() for m in months}
season = np.array([season_of_month[m] for m in d.month])
train_years = set(range(recipe["train_years"][0], recipe["train_years"][1] + 1))


def decompose(year_set):
    """Variances des quatre parts de l'erreur sur les années données, et l'effet province-année de chacune."""
    ys = sorted(year_set & set(np.unique(years)))
    annual = np.full((len(ys), r.shape[1]), np.nan)
    daily_dev = []
    for i, y in enumerate(ys):
        m = years == y
        n = np.isfinite(r[m]).sum(0)
        mean = np.nanmean(r[m], axis=0) if m.any() else np.full(r.shape[1], np.nan)
        keep = n >= recipe["min_days_per_year"]
        annual[i, keep] = mean[keep]
        dev = r[m][:, keep] - mean[keep][None, :]
        daily_dev.append(dev[np.isfinite(dev)])
    province_year = np.nanmean(annual, axis=1)
    station = np.nanmean(annual - province_year[:, None], axis=0)
    station_year = annual - province_year[:, None] - station[None, :]
    parts = {"province-année": np.nanvar(np.repeat(province_year[:, None], annual.shape[1], 1)[np.isfinite(annual)]), "station": np.nanvar(np.repeat(station[None, :], annual.shape[0], 0)[np.isfinite(annual)]), "station-année": np.nanvar(station_year), "jour": np.var(np.concatenate(daily_dev))}
    return parts, dict(zip(ys, province_year)), int(np.isfinite(annual).sum())


rows, effects = [], []
for label, year_set in (("entraînement", train_years), ("hors entraînement", set(range(recipe["out_years"][0], recipe["out_years"][1] + 1)))):
    parts, prov, n_sy = decompose(year_set)
    total = sum(parts.values())
    for k, v in parts.items():
        rows.append({"annees": label, "part": k, "variance": round(float(v), 5), "ecart_type": round(float(np.sqrt(v)), 4), "fraction": round(float(v / total), 4), "annees_stations": n_sy})
    effects += [{"annees": label, "annee": y, "effet_province_annee": round(float(e), 4), "facteur": round(float(np.exp(e)), 3)} for y, e in prov.items()]
table = pd.DataFrame(rows)
print("Parts de la variance de log(observé / simulé), jours mesurés")
print(table.to_string(index=False))
table.to_csv(out / "decomposition.csv", index=False)
pd.DataFrame(effects).to_csv(out / "effet-province-annee.csv", index=False)
print(pd.DataFrame(effects).to_string(index=False))

# Rangs dans la loi empirique des années de référence, par saison : une enveloppe fiable en moyenne sur ces années.
levels = np.array(recipe["levels"])
expected = np.diff(np.concatenate([[0.0], levels, [1.0]]))
ref = np.isin(years, np.arange(recipe["reference_years"][0], recipe["reference_years"][1] + 1))
interval = np.full(r.shape, -1, np.int64)
for s_name in recipe["seasons"]:
    in_season = (season == s_name)[:, None]
    pool = r[ref[:, None] & in_season & np.isfinite(r)]
    cuts = np.quantile(pool, levels)
    m = in_season & np.isfinite(r)
    interval[m] = np.searchsorted(cuts, r[m])
windows = []
first, last = recipe["reference_years"]
for start in range(first, last - recipe["window_years"] + 2):
    w = np.isin(years, np.arange(start, start + recipe["window_years"]))[:, None] & (interval >= 0)
    share = np.bincount(interval[w], minlength=len(levels) + 1) / w.sum()
    windows.append({"debut": start, "fin": start + recipe["window_years"] - 1, "jours_stations": int(w.sum()), "ecart_absolu_moyen": round(float(100 * np.abs(share - expected).mean()), 2), "part_sous_mediane": round(float(100 * share[:int(np.searchsorted(levels, 0.5)) + 1].sum()), 1)})
wt = pd.DataFrame(windows)
print(f"Fenêtres de {recipe['window_years']} ans, rangs dans la loi des erreurs {first}-{last} par saison (attendu : écart 0, part sous la médiane 50 %)")
print(wt.to_string(index=False))
print(f"écart absolu moyen : médiane {wt['ecart_absolu_moyen'].median():.2f}, de {wt['ecart_absolu_moyen'].min():.2f} à {wt['ecart_absolu_moyen'].max():.2f} ; part sous la médiane de {wt['part_sous_mediane'].min():.1f} à {wt['part_sous_mediane'].max():.1f} %")
wt.to_csv(out / "fenetres.csv", index=False)
