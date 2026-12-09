"""Regroupe les plis : comparaison au GRU témoin et régimes, sur toutes les stations jamais vues des plis donnés.

Lit dans chaque dossier `temoin-stations-eNN.csv` (compare_witness.py) et `regimes-eNN.csv` (regime_report.py, à côté de la série). Les stations des plis sont disjointes : chacune compte une fois, jugée par le modèle qui ne l'a pas vue.

Usage : pool_folds.py --epoch e run1 run2 ...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("runs", nargs="+")
args = ap.parse_args()
e = f"e{args.epoch:02d}"
tw = pd.concat([pd.read_csv(Path(r) / f"temoin-stations-{e}.csv", index_col=0) for r in args.runs])
assert tw.index.is_unique
terms = [c[len("graphe_"):] for c in tw.columns if c.startswith("graphe_")]
groups = {"perte": terms, "crue (pointes)": ["pointes"], "etiage (etiage_ete + soutien)": ["etiage_ete", "soutien"]} | {k: [k] for k in terms}
rows = []
for name, cols in groups.items():
    a, b = tw[[f"graphe_{c}" for c in cols]].sum(axis=1), tw[[f"gru_{c}" for c in cols]].sum(axis=1)
    rows.append({"grandeur": name, "graphe": round(float(a.mean()), 3), "gru_temoin": round(float(b.mean()), 3), "part_stations_graphe_meilleur": round(float((a < b).mean()), 2)})
print(f"{len(args.runs)} plis, époque {args.epoch}, {len(tw)} stations jamais vues des deux modèles ; perte du banc, moyenne des stations, plus bas = meilleur")
print(pd.DataFrame(rows).to_string(index=False))
rg = pd.concat([pd.read_csv(Path(r) / f"regimes-{e}.csv") for r in args.runs])
g, w = rg[rg.modele == "graphe"].set_index("station"), rg[rg.modele == "gru"].set_index("station")
lines = []
for col in ["kge", "volume", "crue_max_annuel", "crue_ecart_date_j", "etiage_q7min_ete", "hiver_mesure"]:
    both = g[col].notna() & w[col].notna()
    a, b = g.loc[both, col], w.loc[both, col]
    better = a > b if col == "kge" else (a.abs() < b.abs() if col == "crue_ecart_date_j" else np.abs(np.log(np.clip(a, 1e-6, None))) < np.abs(np.log(np.clip(b, 1e-6, None))))
    lines.append({"grandeur": col, "stations": int(both.sum()), "graphe_mediane": round(float(a.median()), 3), "gru_mediane": round(float(b.median()), 3), "part_graphe_plus_pres": round(float(better.mean()), 2)})
print("Régimes, rapports simulé sur observé (1 = juste), écart de date en jours")
print(pd.DataFrame(lines).to_string(index=False))
