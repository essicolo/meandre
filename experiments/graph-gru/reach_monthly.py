"""Débits mensuels moyens de chaque tronçon, pour les deux passes provinciales (avec et sans prélèvements) de `predict_province.py`.

Les passes écrivent le débit journalier de tous les tronçons (jours, tronçons) ; ce fichier les ramène à la moyenne de chaque mois, assez légère pour être copiée et lue par meandre-analyse. Les mois sont codés année x 12 + mois, comme `mois_serie` des sorties de meandre.

Usage : reach_monthly.py dossier_avec dossier_sans graph.npz out.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

with_dir, without_dir, graph, out = sys.argv[1:5]
dates = pd.DatetimeIndex(np.load(Path(with_dir) / "dates.npy"))
assert np.array_equal(np.load(Path(without_dir) / "dates.npy"), np.load(Path(with_dir) / "dates.npy")), "dates des deux passes différentes"
code = (dates.year * 12 + dates.month).to_numpy()
months = np.unique(code)
g = np.load(graph)
monthly = {}
for name, folder in (("q_month_managed", with_dir), ("q_month_natural", without_dir)):
    q = np.load(Path(folder) / "q.npy", mmap_mode="r")
    monthly[name] = np.stack([np.asarray(q[code == m], np.float64).mean(axis=0) for m in months]).astype(np.float32)
np.savez_compressed(out, months=months, lon=g["lon"], lat=g["lat"], territory=g["territory"], local_node_id=g["local_node_id"], area_km2=g["area_km2_physical"], **monthly)
print(f"{out} : {months.size} mois, {monthly['q_month_managed'].shape[1]} tronçons")
