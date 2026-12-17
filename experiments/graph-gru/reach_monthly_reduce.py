"""Allège la sortie de `reach_monthly.py` : débit annuel moyen de tous les tronçons, séries mensuelles des seuls tronçons où les prélèvements et rejets déplacent le débit annuel.

Un tronçon garde ses séries mensuelles si son débit naturalisé moyen dépasse `min_flow` m³/s et si l'écart relatif du débit annuel entre les deux passes atteint `min_effect` pour cent.

Usage : reach_monthly_reduce.py troncons-mensuels.npz out.npz min_flow min_effect
"""
import sys

import numpy as np

source, out = sys.argv[1:3]
min_flow, min_effect = float(sys.argv[3]), float(sys.argv[4])
z = np.load(source, allow_pickle=True)
managed, natural = z["q_month_managed"].astype(np.float64), z["q_month_natural"].astype(np.float64)
annual_managed, annual_natural = managed.mean(axis=0), natural.mean(axis=0)
effect = 100 * (annual_managed - annual_natural) / np.clip(annual_natural, 1e-6, None)
kept = np.flatnonzero((annual_natural > min_flow) & (np.abs(effect) >= min_effect))
np.savez_compressed(out, months=z["months"], lon=z["lon"], lat=z["lat"], territory=z["territory"], local_node_id=z["local_node_id"], area_km2=z["area_km2"], annual_managed=annual_managed.astype(np.float32), annual_natural=annual_natural.astype(np.float32), kept_nodes=kept, q_month_managed=managed[:, kept].astype(np.float32), q_month_natural=natural[:, kept].astype(np.float32))
print(f"{out} : {z['months'].size} mois, {annual_natural.size} tronçons, séries mensuelles gardées pour {kept.size}")
