"""Météo de bassin de chaque station : précipitation, température moyenne et ETP de référence, moyennes des tronçons en amont pondérées par leur aire locale, (jours, stations).

Lit le forçage restreint aux tronçons en amont des stations (`forcing_upstream.npy`, `etp_upstream.npy`, `upstream_nodes.npy` de la racine des données du banc) ou, à défaut, le forçage complet (`forcing.npy`, `etp.npy`). Sert d'entrée aux têtes de quantiles qui lisent l'état du bassin.

Usage : basin_weather.py racine out.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_graph import upstream_sets  # noqa: E402

root, out = Path(sys.argv[1]), sys.argv[2]
g = np.load(root / "graph.npz")
st = np.load(root / "stations.npz", allow_pickle=True)
names = [c["name"] for c in json.loads((root / "forcing_names.json").read_text(encoding="utf-8"))]
if (root / "forcing_upstream.npy").exists():
    forcing = np.load(root / "forcing_upstream.npy", mmap_mode="r")
    etp = np.load(root / "etp_upstream.npy", mmap_mode="r")
    nodes = np.load(root / "upstream_nodes.npy")
else:
    forcing = np.load(root / "forcing.npy", mmap_mode="r")
    etp = np.load(root / "etp.npy", mmap_mode="r")
    nodes = np.arange(g["topo_order"].shape[0])
column = {int(n): i for i, n in enumerate(nodes)}
sets = upstream_sets(g["edge_index"], st["station_idx"], g["topo_order"].shape[0])
n_days = forcing.shape[0]
# Matrice des poids (tronçons, stations) : aire locale du tronçon sur l'aire du bassin ; un produit matriciel par variable lit le forçage une seule fois.
weights = np.zeros((len(nodes), len(sets)), np.float32)
for k, s in enumerate(sets):
    weights[[column[int(n)] for n in s], k] = g["area_km2_local"][s] / g["area_km2_local"][s].sum()
i_p, i_tmin, i_tmax = names.index("P"), names.index("Tmin"), names.index("Tmax")
precip = np.asarray(forcing[..., i_p], np.float32) @ weights
temperature = (0.5 * (np.asarray(forcing[..., i_tmin], np.float32) + np.asarray(forcing[..., i_tmax], np.float32))) @ weights
reference_et = np.asarray(etp, np.float32) @ weights
np.savez_compressed(out, dates=np.load(root / "dates.npy"), station_ids=st["station_ids"], precip_mm=precip, temperature_c=temperature, etp_mm=reference_et)
print(f"{out} : {n_days} jours, {len(sets)} stations")
