"""Ce qu'une correction idéale d'un seul défaut rendrait à un modèle, station par station, sans rien entraîner.

Deux corrections, ajustées par station sur la période d'entraînement et appliquées à la période jugée :
- transfert : noyau non négatif sur les jours voisins (moindres carrés non négatifs du débit observé sur le débit simulé décalé), qui corrige le synchronisme et l'étalement sans toucher à la production ;
- répartition : correspondance monotone des quantiles simulés vers les quantiles observés, qui corrige la distribution des débits (étiages, pointes) sans toucher au synchronisme.

Si la correction du transfert rend l'essentiel de l'écart à un témoin, le défaut est dans le routage ; si c'est la répartition, il est dans la production.

Usage : ideal_corrections.py serie.csv|npz stations.npz dates.npy out.npz --train-start 2003-01-01 --train-end 2018-12-31 --lags -1 7
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ap = argparse.ArgumentParser()
ap.add_argument("series")
ap.add_argument("stations")
ap.add_argument("dates")
ap.add_argument("out_prefix")
ap.add_argument("--train-start", required=True)
ap.add_argument("--train-end", required=True)
ap.add_argument("--lags", type=int, nargs=2, required=True)  # premier et dernier décalage du noyau, en jours ; négatif : le simulé est en retard
ap.add_argument("--quantiles", type=int, required=True)  # nœuds de la correspondance des quantiles
args = ap.parse_args()

st = np.load(args.stations, allow_pickle=True)
all_dates = pd.DatetimeIndex(np.load(args.dates))
ids = [str(s) for s in st["station_ids"]]
if args.series.endswith(".npz"):
    z = np.load(args.series, allow_pickle=True)
    days = pd.DatetimeIndex(z["dates"])
    pos = {str(s): k for k, s in enumerate(z["station_ids"])}
    q_sim = np.stack([z["q_sim"][:, pos[s]] if s in pos else np.full(days.size, np.nan) for s in ids], 1).astype(np.float64)
else:
    t = pd.read_csv(args.series, index_col=0, parse_dates=True)
    days = pd.DatetimeIndex(t.index)
    q_sim = t.reindex(columns=ids).to_numpy(np.float64)
q_obs = st["q_obs"][all_dates.get_indexer(days)].astype(np.float64)
train = (days >= args.train_start) & (days <= args.train_end)
lags = list(range(args.lags[0], args.lags[1] + 1))
probs = np.linspace(0.0, 1.0, args.quantiles)
out_kernel, out_map, out_both = (np.full_like(q_sim, np.nan) for _ in range(3))
kernels = np.full((len(ids), len(lags)), np.nan)
for s in range(len(ids)):
    sim, obs = q_sim[:, s], q_obs[:, s]
    if not np.isfinite(sim).any():
        continue
    shifted = np.stack([pd.Series(sim).shift(k).fillna(pd.Series(sim)).to_numpy() for k in lags], 1)  # colonne k : débit simulé k jours plus tôt ; aux bords de la série, le débit du jour
    ok = train & np.isfinite(obs) & np.isfinite(shifted).all(1)
    if ok.sum() < 365:
        continue
    kernels[s], _ = nnls(shifted[ok], obs[ok])
    routed = shifted @ kernels[s]
    out_kernel[:, s] = routed
    for source, target in ((sim, out_map), (routed, out_both)):
        ok_m = train & np.isfinite(obs) & np.isfinite(source)
        target[:, s] = np.interp(source, np.quantile(source[ok_m], probs), np.quantile(obs[ok_m], probs))
for name, arr in (("transfert", out_kernel), ("repartition", out_map), ("les-deux", out_both)):
    np.savez_compressed(f"{args.out_prefix}-{name}.npz", dates=days.values, station_ids=np.array(ids), q_sim=arr.astype(np.float32), q_obs=q_obs.astype(np.float32))
done = np.isfinite(kernels).all(1)
mean_lag = (kernels[done] * np.array(lags)).sum(1) / kernels[done].sum(1)
print(f"{int(done.sum())} stations ; somme du noyau, médiane {np.median(kernels[done].sum(1)):.2f} ; décalage moyen du noyau en jours, quartiles {np.percentile(mean_lag, [25, 50, 75]).round(2)} ; poids médian par décalage {dict(zip(lags, np.median(kernels[done] / kernels[done].sum(1, keepdims=True), 0).round(2)))}")
