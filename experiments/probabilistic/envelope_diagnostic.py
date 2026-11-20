"""Biais et dispersion de l'enveloppe de la tête de quantiles, séparés, par strate.

Pour chaque jour-station mesuré : loi lognormale ajustée sur les sept quantiles (les six de la tête et la
médiane, qui est le débit simulé) par moindres carrés du logarithme sur le quantile normal ; σ est sa
pente. Erreur logarithmique e = ln(Q_obs / Q_sim). Une enveloppe fiable a, dans chaque strate, une moyenne
de e nulle (pas de biais de la médiane) et un écart-type de e égal au σ médian annoncé (largeur juste).
L'écart réduit z = (ln Q_obs − μ) / σ combine les deux : moyenne 0 et écart-type 1 attendus.

Strates : mois, territoire (diagnostic seulement, pour lire comme un hydrologue et comparer à Hydrotel),
phase de l'hydrogramme simulé (montée ou baisse du débit simulé depuis la veille) et classe de débit
simulé (rang dans la distribution de la station). Tête brute, sans recalibration.

    python experiments/probabilistic/envelope_diagnostic.py <q.npz> [debut fin]
"""
import sys

import numpy as np
import polars as pl
from scipy.stats import norm

sys.stdout.reconfigure(encoding="utf-8")
path = sys.argv[1]
start, end = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("2022-01-01", "2024-12-31")
z = np.load(path, allow_pickle=True)
dates = np.array([str(d)[:10] for d in z["dates"]])
q_sim = z["q_sim"].astype(np.float64)
q_obs = z["q_obs"].astype(np.float64)
offsets = z["q_quantiles"].astype(np.float64)
taus = np.asarray(z["quantile_taus"], dtype=np.float64)
stations = np.array([str(s) for s in z["station_ids"]])

# Rang du débit simulé dans la distribution de sa station, sur toute la série.
flow_rank = np.full_like(q_sim, np.nan)
for k in range(q_sim.shape[1]):
    v = q_sim[:, k]
    ok = np.isfinite(v)
    flow_rank[ok, k] = (np.argsort(np.argsort(v[ok])) + 0.5) / ok.sum()
rising = np.vstack([np.full((1, q_sim.shape[1]), np.nan), (q_sim[1:] > q_sim[:-1]).astype(float)])

kept = (dates >= start) & (dates <= end)
levels = np.sort(np.append(taus, 0.5))
quantiles = np.concatenate([q_sim[:, :, None] + offsets, q_sim[:, :, None]], axis=2)[:, :, np.argsort(np.append(taus, 0.5))]
ok = kept[:, None] & (q_obs > 0) & (quantiles[..., 0] > 0) & np.isfinite(q_obs) & np.isfinite(rising)
day, sta = np.nonzero(ok)
log_q = np.log(quantiles[day, sta])
z_levels = norm.ppf(levels)
zc = z_levels - z_levels.mean()
sigma = (log_q * zc).sum(axis=1) / (zc ** 2).sum()
mu = log_q.mean(axis=1) - sigma * z_levels.mean()
obs = q_obs[day, sta]
lo, hi = quantiles[day, sta, 0], quantiles[day, sta, -1]
table = pl.DataFrame({
    "month": np.array([int(d[5:7]) for d in dates[day]]),
    "territory": np.array([s.split(":")[0] for s in stations[sta]]),
    "phase": np.where(rising[day, sta] > 0, "montée", "baisse"),
    "flow": np.select([flow_rank[day, sta] < 0.3, flow_rank[day, sta] > 0.9], ["bas (< 30 %)", "haut (> 90 %)"], "moyen"),
    "e": np.log(obs / q_sim[day, sta]),
    "sigma": sigma,
    "z": (np.log(obs) - mu) / sigma,
    "above": obs > hi,
    "below": obs < lo,
})
summary = [
    pl.len().alias("n"),
    pl.col("e").mean().round(2).alias("biais e"),
    pl.col("e").std().round(2).alias("écart-type e"),
    pl.col("sigma").median().round(2).alias("σ annoncé"),
    pl.col("z").mean().round(2).alias("moy z"),
    pl.col("z").std().round(2).alias("é-t z"),
    (100 * pl.col("below").mean()).round(1).alias("% < q05"),
    (100 * pl.col("above").mean()).round(1).alias("% > q95"),
]
print(f"{path} | {start} à {end} | {table.height} jours-stations | attendu : biais 0, écart-type e = σ, z (0, 1), 5 % de chaque côté")
with pl.Config(tbl_rows=30, tbl_cols=12, tbl_width_chars=160, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
    print(table.select(summary))
    for key in ("month", "phase", "flow", "territory"):
        print(table.group_by(key).agg(summary).sort(key))
