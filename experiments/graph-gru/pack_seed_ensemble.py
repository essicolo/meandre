"""Réunit les séries de validation de plusieurs entraînements du même modèle (graines différentes) en un ensemble lisible par `ensemble_judge.py`.

Chaque dossier donne `series-eXX.npz` (débit simulé de toutes les stations, apprises et écartées) à l'époque déclarée dans la recette. Écrit `ensemble.npz` : dates, station_ids, q_members (1, membres, jours, stations), labels, et la moyenne des membres en `q_mean`.

Usage : pack_seed_ensemble.py recette.toml out.npz dossier1 dossier2 ...
"""
import sys
import tomllib
from pathlib import Path

import numpy as np

rc = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["seeds"]
runs = [Path(a) for a in sys.argv[3:]]
series = [np.load(r / f"series-e{rc['epoch']:02d}.npz", allow_pickle=True) for r in runs]
ids = [str(s) for s in series[0]["station_ids"]]
for z in series[1:]:
    assert [str(s) for s in z["station_ids"]] == ids and np.array_equal(z["dates"], series[0]["dates"]), "séries d'entraînements différents par leurs stations ou leurs dates"
q = np.stack([z["q_sim"].astype(np.float32) for z in series])
np.savez_compressed(sys.argv[2], dates=series[0]["dates"], station_ids=np.array(ids), q_members=q[None], labels=np.array([f"{len(runs)} graines"]), q_mean=q.mean(0))
print(f"{sys.argv[2]} : {len(runs)} membres, {q.shape[1]} jours, {q.shape[2]} stations")
