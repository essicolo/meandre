"""Compare, station par station, la perte reconditionnée 2019-2021 du banc de la colonne apprise à celle des deux modèles physiques passés sans entraînement (six tranches du 3 décembre, modèle du 21 novembre), sur leurs stations communes.

Usage : python compare.py <validation-territoire-itNNNN.csv> <perte7-stations-tous.csv> <territoire>
"""
import sys

import pandas as pd

bench = pd.read_csv(sys.argv[1], index_col=0)
ref = pd.read_csv(sys.argv[2], index_col=0)
ref = ref[ref.territoire == sys.argv[3]]
loss = bench.sum(1).rename("colonne_apprise")
common = ref.index.intersection(loss.index)
t = pd.concat([ref.loc[common, ["six", "v1"]].rename(columns={"six": "six_tranches", "v1": "modele_21_novembre"}), loss.loc[common]], axis=1).dropna()
print(f"{len(t)} stations communes ; perte reconditionnee 2019-2021, moyenne des stations :")
print(t.mean().round(3).to_string())
print(f"colonne apprise meilleure que six tranches sur {int((t.colonne_apprise < t.six_tranches).sum())} stations, que le modele du 21 novembre sur {int((t.colonne_apprise < t.modele_21_novembre).sum())}")
print("moyenne par terme (colonne apprise) :")
print(bench.loc[t.index].mean().round(3).to_string())
