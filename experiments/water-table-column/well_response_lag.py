"""Délai de réponse des puits en nappe libre aux pluies, sans simulation : il dit à quelle vitesse l'eau traverse la zone non saturée.

Pour chaque puits en nappe libre non influencé, d'avril à novembre (sol non gelé), corrélation entre l'apport journalier du tronçon du puits et la remontée de la nappe (baisse de la profondeur) k jours plus tard, k de 0 à 30 : délai du maximum. Puis, sur les épisodes d'au moins 20 mm en trois jours précédés de trois jours secs, remontée de la nappe en 1, 3, 7 et 15 jours et délai jusqu'au niveau le plus haut.
Usage : well_response_lag.py <entrees-quebec.npz>
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

e = np.load(sys.argv[1], allow_pickle=True)
dates = pd.to_datetime(np.array(e["dates"], dtype="datetime64[D]"))
apport, coords = e["apport"], e["node_coords"]
season = np.asarray(dates.month.isin(range(4, 12)))
wells = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-puits.parquet")
wells = wells[(wells.confinement == "Libre") & (wells.influence != "Oui")]
levels = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-niveaux-journaliers.parquet", columns=["puits", "date", "niveau_m"])
levels["date"] = pd.to_datetime(levels.date)
tree = cKDTree(np.c_[coords[:, 0] * np.cos(np.deg2rad(coords[:, 1])), coords[:, 1]])
rows = []
for _, w in wells.iterrows():
    dist, node = tree.query([w.lon * np.cos(np.deg2rad(w.lat)), w.lat])
    if dist * 111.0 > 10.0:
        continue
    d = levels[levels.puits == w.puits].set_index("date").niveau_m.reindex(dates).to_numpy()
    rise = -np.diff(d, prepend=np.nan)
    p = apport[:, node]
    corr = []
    for k in range(31):
        x, y = p[: len(p) - k], rise[k:]
        ok = np.isfinite(y) & season[k:]
        corr.append(np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 200 else np.nan)
    corr = np.array(corr)
    if not np.isfinite(corr).any():
        continue
    events = []
    p3 = pd.Series(p).rolling(3).sum().to_numpy()
    for t in range(6, len(p) - 20):
        if season[t] and p3[t] >= 20 and p[t - 5:t - 2].sum() < 1 and np.isfinite(d[t - 3]) and np.isfinite(d[t:t + 16]).all():
            base = d[t - 3]
            events.append([base - d[t + j] for j in (1, 3, 7, 15)] + [int(np.argmin(d[t - 2:t + 16]))])
    ev = np.array(events) if events else np.full((1, 5), np.nan)
    rows.append({"puits": w.puits, "aquifere": w.aquifere, "delai_correlation_j": int(np.nanargmax(corr)), "correlation_max": float(np.nanmax(corr)), "episodes": len(events), "remontee_1j_m": np.nanmedian(ev[:, 0]), "remontee_3j_m": np.nanmedian(ev[:, 1]), "remontee_7j_m": np.nanmedian(ev[:, 2]), "remontee_15j_m": np.nanmedian(ev[:, 3]), "delai_pic_j": np.nanmedian(ev[:, 4])})
t = pd.DataFrame(rows)
print(f"{len(t)} puits en nappe libre non influencés, avril à novembre")
for c, label in (("delai_correlation_j", "délai de la corrélation maximale pluie-remontée (jours)"), ("correlation_max", "corrélation maximale"), ("episodes", "épisodes de 20 mm et plus après 3 jours secs"), ("remontee_1j_m", "remontée après 1 jour (m)"), ("remontee_3j_m", "après 3 jours (m)"), ("remontee_7j_m", "après 7 jours (m)"), ("remontee_15j_m", "après 15 jours (m)"), ("delai_pic_j", "délai jusqu'au niveau le plus haut (jours, depuis 2 jours avant l'épisode)")):
    s = t[c].dropna()
    print(f"  {label} : {s.median():.3g} ({s.quantile(0.25):.3g} à {s.quantile(0.75):.3g}, n = {len(s)})")
for aq, g in t.groupby("aquifere"):
    print(f"  {aq} : délai de corrélation {g.delai_correlation_j.median():.0f} j, délai du pic {g.delai_pic_j.median():.0f} j, remontée à 3 jours {g.remontee_3j_m.median():.3f} m, n = {len(g)}")
print(f"  puits dont la remontée la plus forte arrive dans les 3 jours : {(t.delai_correlation_j <= 3).mean():.0%}")
