"""Quelle recette de perte préfère la série nette à chaque défaut du modèle (chantier 10 sexies).

Le modèle ne choisit pas entre la vérité et un défaut, il choisit entre deux erreurs : rester net avec
un jour de retard, ou lisser, figer l'hiver, raboter les pointes, relever l'étiage d'été. On déforme
la série observée décalée d'un jour, et on demande à chaque recette, terme par terme avec ses poids,
si elle note mieux le défaut que la série nette. Une recette qui préfère un défaut sur une station
ne l'empêchera jamais par l'entraînement sur cette station.

Séries : débits observés 2001-2021 des stations du modèle figé (au moins 95 % de jours observés).
Recettes : celle en vigueur, la recette équilibrée de septembre (CLAUDE.md), chacune avec et sans le
terme des minimums d'été, et le NSE* seul.

    python experiments/loss-design/recipe-bench.py <q-...npz>
"""
import sys

import numpy as np
import pandas as pd
import torch

from meandre.training.loss import HydroLoss

TERMS = ("w_kge", "w_pbias", "w_mse", "w_log_mse", "w_low_flow", "w_fdc_low", "w_dq", "w_r", "w_beta", "w_gamma", "w_peak_ratio", "w_summer_min")
CURRENT = {"w_kge": 1.0, "w_pbias": 0.5, "w_mse": 0.1, "w_log_mse": 0.3, "w_low_flow": 1.0, "w_fdc_low": 1.0, "w_dq": 0.5}
BALANCED = {"w_r": 0.15, "w_beta": 1.0, "w_gamma": 0.15, "w_peak_ratio": 0.15, "w_fdc_low": 1.0, "w_dq": 0.15}
RECIPES = {
    "en vigueur": CURRENT,
    "en vigueur + été": {**CURRENT, "w_summer_min": 1.0},
    "équilibrée": BALANCED,
    "équilibrée + été": {**BALANCED, "w_summer_min": 1.0},
    # Perte unique des collègues (NSE* de Kratzert et al., HESS 2019) : écart quadratique divisé par la variance de chaque station, moyenné sur les stations.
    "NSE* seul": {"w_mse": 1.0},
}
WINTER = (12, 1, 2, 3)
SUMMER = (6, 7, 8, 9)


def smooth(q, f):
    k = np.ones(f) / f
    return np.convolve(np.pad(q, (f, f), mode="edge"), k, mode="same")[f:-f]


def candidates(q, months):
    """La série nette en retard d'un jour, et les défauts appliqués à elle."""
    late = np.concatenate([q[:1], q[:-1]])
    out = {"net, en retard d'un jour": late}
    for f in (7, 30):
        out[f"lissage {f} j"] = smooth(late, f)
    frozen = late.copy()
    winter = np.isin(months, WINTER)
    i = 0
    while i < len(frozen):
        if not winter[i]:
            i += 1
            continue
        e = i
        while e < len(frozen) and winter[e]:
            e += 1
        if e - i > 20:
            shape = np.exp(np.log(0.83) * np.arange(e - i) / (e - i))
            frozen[i:e] = shape * (late[i:e].mean() / shape.mean())
        i = e
    out["hiver figé, volume conservé"] = frozen
    planed = late.copy()
    q75 = np.quantile(q, 0.75)
    planed[planed > q75] = q75 + 0.7 * (planed[planed > q75] - q75)
    out["pointes rabotées de 30 %"] = planed
    summer = np.isin(months, SUMMER)
    low = late.copy()
    q30 = np.quantile(q[summer], 0.3)
    low[summer & (low < q30)] *= 1.3
    out["étiage d'été relevé de 30 %"] = low
    taken = late.copy()
    taken[summer] = np.maximum(taken[summer] - 0.05 * q.mean(), 0.1 * taken[summer])
    out["prélèvement d'été de 5 % du débit moyen"] = taken
    return out


def term_values(q_obs, q_sim, doy, var, q75):
    """Chaque terme seul, sur une station."""
    o = torch.tensor(q_obs, dtype=torch.float64).unsqueeze(1)
    s = torch.tensor(q_sim, dtype=torch.float64).unsqueeze(1)
    out = {}
    for term in TERMS:
        weights = {t: 0.0 for t in TERMS} | {term: 1.0}
        f = HydroLoss(w_nse=0.0, w_physics=0.0, per_station=True, station_var=torch.tensor([var], dtype=torch.float64), peak_threshold=torch.tensor([q75], dtype=torch.float64), **weights)
        f.doy_block = doy
        f.day_block = torch.arange(len(q_obs))
        with torch.no_grad():
            _, comps = f(q_obs=o, q_sim=s, station_mask=torch.ones(1, dtype=torch.bool))
        key = {"w_kge": "kge_loss", "w_pbias": "pbias_loss", "w_mse": "mse_loss", "w_log_mse": "log_mse_loss", "w_low_flow": "etiage_loss", "w_fdc_low": "fdc_bas_loss", "w_dq": "dq_loss", "w_r": "r_loss", "w_beta": "beta_loss", "w_gamma": "gamma_loss", "w_peak_ratio": "peak_ratio_loss", "w_summer_min": "summer_min_loss"}[term]
        out[term] = float(comps[key])
    return out


def main(path):
    z = np.load(path, allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    keep = (dates >= "2001-01-01") & (dates <= "2021-12-31")
    dates = dates[keep]
    months = dates.month.to_numpy()
    doy = torch.tensor(dates.dayofyear.to_numpy())
    rows = []
    for j, station in enumerate(z["station_ids"]):
        q = z["q_obs"][keep, j].astype(float)
        if np.isfinite(q).mean() < 0.95 or np.nanmin(q) <= 0:
            continue
        # Les lacunes sont comblées pour construire les déformations, puis remises dans l'observé.
        filled = pd.Series(q).interpolate(limit_direction="both").to_numpy()
        var, q75 = float(np.nanvar(q)), float(np.nanquantile(q, 0.75))
        for name, sim in candidates(filled, months).items():
            rows.append({"station": str(station), "candidate": name, **term_values(q, sim, doy, var, q75)})
    t = pd.DataFrame(rows)
    for recipe, w in RECIPES.items():
        t[recipe] = sum(w.get(k, 0.0) * t[k] for k in TERMS)
    ref = t[t.candidate == "net, en retard d'un jour"].set_index("station")
    print(f"{ref.shape[0]} stations, 2001-2021. Part des stations où la recette PRÉFÈRE le défaut à la série nette en retard d'un jour :")
    print(f"{'défaut':42s}" + "".join(f"{r:>20s}" for r in RECIPES))
    for name, g in t[t.candidate != "net, en retard d'un jour"].groupby("candidate", sort=False):
        g = g.set_index("station")
        print(f"{name:42s}" + "".join(f"{100 * float((g[r] < ref.loc[g.index, r]).mean()):19.0f}%" for r in RECIPES))
    print("\nÉcart médian de la recette entre le défaut et la série nette, en pour cent de la note nette (positif : le défaut coûte) :")
    for name, g in t[t.candidate != "net, en retard d'un jour"].groupby("candidate", sort=False):
        g = g.set_index("station")
        print(f"{name:42s}" + "".join(f"{100 * float(np.median((g[r] - ref.loc[g.index, r]) / ref.loc[g.index, r].abs())):+19.1f}%" for r in RECIPES))
    t.to_csv(".reports/recipe-bench.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
