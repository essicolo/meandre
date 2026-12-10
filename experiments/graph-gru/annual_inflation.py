"""Enveloppe de la tête de quantiles élargie par un facteur annuel aléatoire, variance choisie sur une période et jugée sur la suivante.

La part annuelle de l'erreur, log(observé / simulé), est plus grande hors des années d'entraînement que dedans (`error_decomposition.py`), et la tête, ajustée sur ces années, la sous-estime. On ajoute à l'écart logarithmique de chaque quantile à la médiane une variable gaussienne indépendante de variance s², commune à une année : d'_τ = signe(d_τ) · racine(d_τ² + (z_τ s)²), z_τ le quantile normal du niveau τ. C'est exact pour une loi normale de part et d'autre de la médiane et laisse la médiane au débit simulé.

Pour chaque variance de la grille `log_variances`, le jugement donne par période et par saison la part des observations dans les huit intervalles délimités par les sept quantiles, l'écart absolu moyen à l'attendu, la part dans l'intervalle à 90 % et la perte des sept quantiles sur les débits divisés par le débit moyen observé de la station sur `scale_period`, lu dans la série complète. La variance retenue est celle de perte minimale sur `select_period` ; `judge_period` reste hors du choix.

Usage : annual_inflation.py recette.toml stations-quantiles.npz series.npz out.csv
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["inflation"]
z = np.load(sys.argv[2], allow_pickle=True)
d = pd.DatetimeIndex(z["dates"])
obs, sim = z["q_obs"].astype(np.float64), z["q_sim"].astype(np.float64)
taus = np.asarray(z["taus"], np.float64)
quant = sim[..., None] + z["q_quantiles"].astype(np.float64)  # (jours, stations, K), sans la médiane
levels = np.sort(np.concatenate([taus, [0.5]]))
n_low = int((taus < 0.5).sum())
expected = np.diff(np.concatenate([[0.0], levels, [1.0]]))
z_tau = norm.ppf(taus)
zs = np.load(sys.argv[3], allow_pickle=True)
ds = pd.DatetimeIndex(zs["dates"])
s_mask = np.asarray((ds >= rc["scale_period"][0]) & (ds <= rc["scale_period"][1]))
cols = [list(map(str, zs["station_ids"])).index(str(s_)) for s_ in z["station_ids"]]
scale = np.nanmean(np.where(s_mask[:, None], zs["q_obs"][:, cols].astype(np.float64), np.nan), axis=0)
scale = np.where(np.isfinite(scale) & (scale > 0), scale, np.nan)
season_of_month = {m: name for name, months in rc["seasons"].items() for m in months}
season = np.array([season_of_month[m] for m in d.month])
valid = np.isfinite(obs) & (obs > 0) & np.isfinite(sim) & (sim > 0) & np.isfinite(scale)[None, :] & np.all(np.isfinite(quant) & (quant > 0), axis=2)
rows = []
for s2 in rc["log_variances"]:
    offset = np.log(quant / sim[..., None])
    widened = np.sign(offset) * np.sqrt(offset ** 2 + (z_tau * np.sqrt(s2)) ** 2)
    q7 = np.concatenate([sim[..., None] * np.exp(widened[..., :n_low]), sim[..., None], sim[..., None] * np.exp(widened[..., n_low:])], axis=2) / scale[None, :, None]
    y = obs / scale[None, :]
    for p_name, (start, end) in rc["periods"].items():
        window = np.asarray((d >= start) & (d <= end))
        for s_name, months in {"année": list(range(1, 13)), **rc["seasons"]}.items():
            m = valid & window[:, None] & np.isin(d.month, months)[:, None]
            yy, qq = y[m], q7[m]
            rank = (yy[:, None] > qq).sum(1)
            share = np.bincount(rank, minlength=len(levels) + 1) / rank.size
            resid = yy[:, None] - qq
            pinball = np.maximum(levels * resid, (levels - 1.0) * resid).mean()
            rows.append({"variance_log": s2, "periode": p_name, "saison": s_name, "jours_stations": int(rank.size), "ecart_absolu_moyen": round(float(100 * np.abs(share - expected).mean()), 2), "sous_q05": round(float(100 * share[0]), 1), "sur_q95": round(float(100 * share[-1]), 1), "dans_90": round(float(100 * ((yy > qq[:, 0]) & (yy < qq[:, -1])).mean()), 1), "perte_7_quantiles": round(float(pinball), 5)})
table = pd.DataFrame(rows)
table.to_csv(sys.argv[4], index=False)
year = table[table["saison"] == "année"]
print(year.pivot_table(index="variance_log", columns="periode", values=["perte_7_quantiles", "dans_90", "ecart_absolu_moyen", "sous_q05", "sur_q95"]).to_string())
sel = year[year["periode"] == rc["select_period"]].sort_values("perte_7_quantiles").iloc[0]
judged = year[(year["periode"] == rc["judge_period"])].set_index("variance_log")
print(f"variance retenue sur {rc['select_period']} : {sel['variance_log']} ; sur {rc['judge_period']}, perte {judged.loc[sel['variance_log'], 'perte_7_quantiles']} contre {judged.loc[0.0, 'perte_7_quantiles']} sans élargissement, dans l'intervalle à 90 % {judged.loc[sel['variance_log'], 'dans_90']} contre {judged.loc[0.0, 'dans_90']} %")
print(table[table["variance_log"].isin([0.0, sel["variance_log"]]) & (table["saison"] != "année")].to_string(index=False))
