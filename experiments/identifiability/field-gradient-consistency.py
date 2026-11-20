"""Cohérence du gradient de la perte par rapport aux sorties du champ, d'un bloc d'entraînement à l'autre.

Lit le fichier de la sonde `MEANDRE_SONDE_CONFLIT` (blocs × tronçons × sorties brutes du champ, sans pas
d'optimisation). Une sortie s'apprend si le débit la pousse dans un sens constant : pour chaque sortie, norme du
gradient par bloc, cosinus moyen entre les gradients de deux blocs, et part des tronçons (parmi ceux qui reçoivent
un gradient) où le signe du gradient est le même dans au moins trois blocs sur quatre. Une sortie dont le cosinus
est proche de zéro reçoit du bruit : l'optimiseur la promène sans direction.

Usage : python field-gradient-consistency.py <sonde.npy> [sortie ...]
"""
import dataclasses
import sys

import numpy as np

from meandre.spatial.field_network import SpatialParams

sys.stdout.reconfigure(encoding="utf-8")
g = np.load(sys.argv[1]).astype(np.float64)
names = [f.name for f in dataclasses.fields(SpatialParams)][:g.shape[2]]
wanted = sys.argv[2:] or names
print(f"{g.shape[0]} blocs, {g.shape[1]} tronçons, {g.shape[2]} sorties")
rows = []
for name in wanted:
    x = g[:, :, names.index(name)]
    norms = np.linalg.norm(x, axis=1)
    live = np.abs(x).sum(axis=0) > 0
    if not live.any() or (norms == 0).all():
        rows.append((name, 0.0, float("nan"), float("nan"), 0.0, float("nan")))
        continue
    unit = x / np.maximum(norms[:, None], 1e-300)
    cos = unit @ unit.T
    pairs = cos[np.triu_indices(len(x), 1)]
    total = x.sum(axis=0)
    same = (np.sign(x[:, live]) == np.sign(total[live])[None, :]).mean(axis=0)
    rows.append((name, float(np.median(norms)), float(pairs.mean()), float((same >= 0.75).mean()), float(live.mean()), float((total[live] < 0).mean())))
print("sortie | norme médiane du gradient par bloc | cosinus moyen entre blocs | tronçons au signe constant (3 blocs sur 4) | tronçons recevant un gradient | part où la perte demande une hausse")
for name, norm, cos, same, live, up in sorted(rows, key=lambda r: -r[1]):
    print(f"{name} | {norm:.3e} | {cos:+.2f} | {same:.2f} | {live:.2f} | {up:.2f}")
