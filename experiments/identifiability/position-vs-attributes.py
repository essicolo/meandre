"""Part de chaque parametre appris qui suit la position, et part qui suit les attributs (2026-11-17).

Le champ spatial du modele fige n'a pas de code libre par troncon : chaque parametre est une fonction
de la position et des attributs du troncon, et de rien d'autre. Position et attributs etant lies
(l'altitude, la texture et l'occupation varient dans l'espace), une decomposition de variance simple
ne tranche pas. On ajuste donc, par parametre, trois modeles de substitution (arbres boostes) :
position seule, attributs seuls, les deux, et on lit quatre nombres.

- r2_deux : controle, doit etre proche de 1 (sinon il manque une entree du champ).
- propre_position = r2_deux - r2_attributs : ce que la position apporte que les attributs n'ont pas.
- propre_attributs = r2_deux - r2_position : ce que les attributs apportent que la position n'a pas.
- transfert = R2 des attributs seuls quand un territoire entier est tenu a l'ecart : la part du
  parametre qu'une loi sur les attributs retrouve la ou le modele n'a rien vu.

Les trois premiers viennent d'une validation croisee a plis aleatoires (ils decrivent la carte telle
qu'elle est), le dernier d'une validation par territoire. Chaque parametre est mis en scores normaux
(rangs), pour que les R2 se comparent d'un parametre a l'autre. L'accord entre graines (correlation de
rang de la carte entre deux entrainements) dit si la carte est contrainte par les donnees ; sans
accord, les autres colonnes ne decrivent qu'un tirage.

Usage : position-vs-attributes.py <reach-quebec-gele.npz> <territorial-raw-QC.parquet>
        <dossier des bases DuckDB> <sortie.csv> [champs-graine-a.npz champs-graine-b.npz]
"""
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

reach_path, attributes_path, database_dir, output_path = sys.argv[1:5]
seed_paths = sys.argv[5:7]

reach = np.load(reach_path)
coords = reach["coords"].astype(float)
table = pd.read_parquet(attributes_path)

# Ordre des territoires dans le domaine provincial, retrouve par les coordonnees des troncons.
segments = {}
for region in table.region.unique():
    con = duckdb.connect(f"{database_dir}/{region}.duckdb", read_only=True)
    xy = con.execute("select lon, lat from nodes order by node_idx").fetchnumpy()
    con.close()
    first = np.flatnonzero((np.abs(coords[:, 0] - xy["lon"][0]) < 1e-5) & (np.abs(coords[:, 1] - xy["lat"][0]) < 1e-5))
    for start in first:
        block = coords[start:start + len(xy["lon"])]
        if len(block) == len(xy["lon"]) and np.allclose(block[:, 0], xy["lon"], atol=1e-5) and np.allclose(block[:, 1], xy["lat"], atol=1e-5):
            segments[region] = start
order = sorted(segments, key=segments.get)
attributes = pd.concat([table[table.region == region] for region in order], ignore_index=True)
if len(attributes) != len(coords):
    raise SystemExit(f"alignement impossible : {len(attributes)} lignes d'attributs pour {len(coords)} troncons")
territory = attributes.pop("region").to_numpy()
print(f"{len(coords)} troncons, {len(order)} territoires ({' '.join(order)}), {attributes.shape[1]} attributs")

X_position = coords
X_attributes = attributes.to_numpy(float)
X_both = np.hstack([X_position, X_attributes])
random_folds = KFold(n_splits=5, shuffle=True, random_state=0)
territory_folds = GroupKFold(n_splits=len(order))
seeds = [np.load(p) for p in seed_paths]


def r2(X, y, folds, groups=None):
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0)
    predicted = cross_val_predict(model, X, y, cv=folds, groups=groups)
    return 1.0 - np.mean((y - predicted) ** 2) / np.var(y)


rows = []
for key in reach.files:
    if not key.startswith("param_"):
        continue
    values = reach[key].astype(float)
    if np.std(values) < 1e-9 * max(1.0, abs(np.mean(values))):
        continue
    y = norm.ppf((rankdata(values) - 0.5) / len(values))
    r2_position = r2(X_position, y, random_folds)
    r2_attributes = r2(X_attributes, y, random_folds)
    r2_both = r2(X_both, y, random_folds)
    transfer = r2(X_attributes, y, territory_folds, territory)
    name = key[len("param_"):]
    agreement = spearmanr(seeds[0][name], seeds[1][name])[0] if len(seeds) == 2 and name in seeds[0].files else np.nan
    rows.append(dict(parametre=name, r2_position=r2_position, r2_attributs=r2_attributes, r2_deux=r2_both, propre_position=r2_both - r2_attributes, propre_attributs=r2_both - r2_position, transfert=transfer, accord_graines=agreement))
    print(name, " ".join(f"{k}={v:.2f}" for k, v in rows[-1].items() if k != "parametre"), flush=True)

result = pd.DataFrame(rows).sort_values("propre_position", ascending=False)
result.to_csv(output_path, index=False)
pd.set_option("display.width", 250)
print()
print(result.round(2).to_string(index=False))
