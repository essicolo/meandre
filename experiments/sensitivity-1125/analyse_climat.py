"""Lecture des variantes de forçage : par station, rapport à la référence du volume annuel, de la pointe annuelle et de l'étiage d'été (minimum annuel de la moyenne sur 7 jours, juin à octobre), et décalage en jours du centre de masse de la crue (mars à juin), sur 2022-2024 ; médianes et quartiles sur les stations.

Usage : python experiments/sensitivity-1125/analyse_climat.py <dossier des q-*.npz>
Grandeurs calculées sur le débit simulé seul, aux 169 stations ; une station sans débit simulé fini est écartée.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl


def signatures(q, dates):
    """Grandeurs par station : moyenne des trois années pour chaque grandeur."""
    d = pl.Series(dates).str.to_date()
    years, months, doy = d.dt.year().to_numpy(), d.dt.month().to_numpy(), d.dt.ordinal_day().to_numpy()
    out = {"volume": [], "pointe": [], "etiage_ete": [], "centre_crue": []}
    for y in np.unique(years):
        k = years == y
        qy = q[k]
        out["volume"].append(np.nanmean(qy, 0))
        out["pointe"].append(np.nanmax(qy, 0))
        summer = qy[(months[k] >= 6) & (months[k] <= 10)]
        q7 = np.stack([np.convolve(summer[:, j], np.ones(7) / 7, mode="valid") for j in range(q.shape[1])], 1)
        out["etiage_ete"].append(np.nanmin(q7, 0))
        spring = (months[k] >= 3) & (months[k] <= 6)
        w = qy[spring]
        out["centre_crue"].append((w * doy[k][spring][:, None]).sum(0) / w.sum(0))
    return {k: np.nanmean(np.stack(v), 0) for k, v in out.items()}


folder = Path(sys.argv[1])
files = {p.stem[2:]: np.load(p, allow_pickle=True) for p in sorted(folder.glob("q-*.npz"))}
ref = signatures(files["base"]["q_sim"].astype(np.float64), list(files["base"]["dates"]))
rows = []
for name, z in files.items():
    if name == "base":
        continue
    s = signatures(z["q_sim"].astype(np.float64), list(z["dates"]))
    row = {"variante": name}
    for k in ("volume", "pointe", "etiage_ete"):
        r = s[k] / ref[k]
        r = r[np.isfinite(r)]
        row[f"{k} (médiane)"] = float(np.median(r))
        row[f"{k} (quartiles)"] = f"{np.quantile(r, 0.25):.3f} à {np.quantile(r, 0.75):.3f}"
    dc = s["centre_crue"] - ref["centre_crue"]
    dc = dc[np.isfinite(dc)]
    row["décalage de la crue, jours (médiane)"] = float(np.median(dc))
    rows.append(row)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
print(pl.DataFrame(rows))
