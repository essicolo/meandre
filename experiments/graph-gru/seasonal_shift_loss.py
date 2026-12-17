"""Ce que la perte de débit dit d'un déplacement saisonnier de volume, sur l'hydrogramme observé, sans modèle.

Chaque déformation s'applique aux débits observés des stations, puis la perte d'entraînement (`fit_basins.training_loss`, sept termes) compare l'observé à sa déformation. Déformations : un jour de retard ; moyenne mobile de trois jours ; volume de septembre-octobre multiplié par 1,6 et celui de décembre à février réduit pour garder le volume annuel ; volumes mensuels du modèle (chaque jour observé multiplié par le rapport simulé sur observé de son mois et de sa station, sur toute la série) ; enfin le modèle lui-même. La période est celle de la validation enregistrée.

    python experiments/graph-gru/seasonal_shift_loss.py runs/pli-2-cellule/series-e07.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learned-column"))
from fit_basins import TERMS, validation_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series")
    ap.add_argument("--start", default="2003-01-01")
    ap.add_argument("--stop", default="2018-12-31")
    args = ap.parse_args()
    z = np.load(args.series)
    dates = pd.DatetimeIndex(z["dates"])
    keep = (dates >= args.start) & (dates <= args.stop)
    obs = z["q_obs"][keep].astype(np.float64)
    sim = z["q_sim"][keep].astype(np.float64)
    dates = dates[keep]
    good = (np.isfinite(obs).sum(0) >= 365) & np.isfinite(sim).all(0)
    obs, sim = obs[:, good], sim[:, good]
    month = dates.month.to_numpy()
    year = dates.year.to_numpy()
    filled = np.where(np.isfinite(obs), obs, np.nanmean(obs, 0))
    autumn = np.isin(month, [9, 10])
    winter = np.isin(month, [12, 1, 2])
    shift = filled.copy()
    for y in np.unique(year):
        a = autumn & (year == y)
        w = winter & (year == y)
        extra = 0.6 * filled[a].sum(0)
        shift[a] *= 1.6
        shift[w] *= np.clip(1.0 - extra / np.maximum(filled[w].sum(0), 1e-9), 0.0, None)
    monthly = filled.copy()
    ok = np.isfinite(obs)
    for m in range(1, 13):
        sel = month == m
        ratio = np.where(ok[sel], sim[sel], 0).sum(0) / np.maximum(np.where(ok[sel], obs[sel], 0).sum(0), 1e-9)
        monthly[sel] *= ratio
    smooth = pd.DataFrame(filled).rolling(3, center=True, min_periods=1).mean().to_numpy()
    lag = np.vstack([filled[:1], filled[:-1]])
    thresholds = torch.tensor(np.nanquantile(obs, 0.75, axis=0))
    doy = torch.tensor(dates.dayofyear.to_numpy())
    q_obs = torch.tensor(obs)
    rows = []
    for name, q in (("retard d'un jour", lag), ("moyenne mobile de 3 jours", smooth), ("septembre-octobre x1,6, hiver réduit", shift), ("volumes mensuels du modèle", monthly), ("modèle", sim)):
        tab = validation_table(q_obs, torch.tensor(q), doy, thresholds, list(range(obs.shape[1])))
        row = tab.median().to_dict()
        row = {"deformation": name, "perte_mediane": float(tab.sum(1).median()), **{k: round(float(v), 3) for k, v in row.items()}}
        rows.append(row)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"Perte de débit de l'observé déformé contre l'observé, médiane de {obs.shape[1]} stations, {args.start} à {args.stop} ; termes : {', '.join(TERMS)}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
