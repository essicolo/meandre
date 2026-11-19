"""Quel réservoir du modèle porte le débit pendant les décrues observées en temps sec.

Lit un fichier `ETL_DUMP_STATIONS` (flux moyens sur le bassin amont de chaque station) et le fichier
`ETL_DUMP_Q` de la même passe. Jours retenus : juin à octobre, à l'intérieur des séquences où le débit
observé décroît strictement pendant au moins quatre intervalles. Sur ces jours, part de chaque
composante de la production du bassin : surface (prod_surf), hypodermique (prod_hypo, couches 2 et 3),
nappe (prod_base), puis taux de décroissance de chacune.

Usage : python recession-components.py <stations.npz> <q.npz>
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
MONTHS = (6, 7, 8, 9, 10)
stations_path, q_path = sys.argv[1:3]
st = np.load(stations_path, allow_pickle=True)
qd = np.load(q_path, allow_pickle=True)
assert list(st["station_ids"]) == list(qd["station_ids"]) and list(st["dates"]) == list(qd["dates"])
months = np.array([int(x[5:7]) for x in qd["dates"]])
# Avec le flux latéral de la couche 3 (diagnostic layer3_lateral), l'hypodermique se sépare en couche 2 et couche 3.
basin = {k: st[f"basin_{k}"] for k in ("prod_surf", "prod_hypo", "prod_base")}
if "basin_layer3_lateral" in st.files:
    basin["couche3"] = st["basin_layer3_lateral"]
    basin["couche2"] = basin["prod_hypo"] - basin["couche3"]
    del basin["prod_hypo"]
parts = {k: [] for k in basin}
rates = {k: [] for k in ("q_obs", "q_sim", *basin)}
for j in range(len(qd["station_ids"])):
    obs = qd["q_obs"][:, j]
    falling = (obs[1:] < obs[:-1]) & np.isin(months[1:], MONTHS) & np.isfinite(obs[1:]) & np.isfinite(obs[:-1])
    start = None
    for t in range(len(falling) + 1):
        if t < len(falling) and falling[t]:
            start = t if start is None else start
            continue
        if start is not None and t - start >= 4:
            days = np.arange(start, t + 1)
            total = sum(basin[k][days, j] for k in parts)
            for k in parts:
                parts[k].append(np.mean(basin[k][days, j] / np.maximum(total, 1e-9)))
            series = {"q_obs": obs, "q_sim": qd["q_sim"][:, j], **{k: basin[k][:, j] for k in parts}}
            for k, x in series.items():
                a, b = x[t - 2], x[t]
                if a > 0 and b > 0:
                    rates[k].append(-np.log(b / a) / 2)
        start = None
print("séquences de décrue observées :", len(parts["prod_base"]))
for k in parts:
    print(f"part de {k} dans la production du bassin : médiane {np.median(parts[k]):.2f}")
for k, v in rates.items():
    print(f"temps de décrue de {k} en fin de séquence : médiane {1 / np.median(v):.1f} j ({len(v)} séquences)")
