"""Jeu de données réduit aux tronçons en amont des stations, pour entraîner sur une autre machine (Ubuntu, Narval, RunPod) sans copier le forçage des 27 834 tronçons.

Écrit dans le dossier de sortie : les petits fichiers du jeu complet (graphe, attributs, stations, prélèvements, noms), le forçage et l'ETP des seuls tronçons en amont (`forcing_upstream.npy`, `etp_upstream.npy`, `upstream_nodes.npy`), NEISIM réduit aux mêmes tronçons (`neisim_upstream.npz`), les tables auxiliaires lues par `train_graph.py`, les cibles de récession et les plis du banc. `train_graph.py` lit ces fichiers quand ils existent.

Usage : python export_upstream.py <config.toml> <dossier de sortie>
"""
import shutil
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_graph import REPO, independent_groups, upstream_sets  # noqa: E402

cfg = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
root = Path(cfg["data"]["root"])
g = np.load(root / "graph.npz")
st = np.load(root / "stations.npz")
sets = upstream_sets(g["edge_index"], st["station_idx"], g["topo_order"].shape[0])
nodes = np.unique(np.concatenate([n for _, n in independent_groups(sets)]))
for f in ("dates.npy", "graph.npz", "static.npy", "static_names.json", "forcing_names.json", "stations.npz", "withdrawals.npz", "README.md"):
    shutil.copy2(root / f, out / f)
np.save(out / "upstream_nodes.npy", nodes)
forcing = np.load(root / "forcing.npy", mmap_mode="r")
np.save(out / "forcing_upstream.npy", np.ascontiguousarray(forcing[:, nodes, :]))
np.save(out / "etp_upstream.npy", np.ascontiguousarray(np.load(root / "etp.npy", mmap_mode="r")[:, nodes]))
aux = Path(cfg["data"]["auxiliary"])
(out / "auxiliaires").mkdir(exist_ok=True)
for f in ("siigsol-troncons.parquet", "profondeur-roc-troncons-20261201.parquet", "longueur-versant-grhq-20261201.parquet", "humidite-lidar-troncons.parquet", "irda-drainage-troncons.parquet", "profondeur-lit-troncons-20261201.parquet"):
    shutil.copy2(aux / f, out / "auxiliaires" / f)
keep = set(nodes.tolist())
index = {(t, int(i)): k for k, (t, i) in enumerate(zip(g["territory"], g["local_index"]))}
for terr in np.unique(g["territory"]):
    path = aux / f"neisim-{terr}.npz"
    if not path.exists():
        continue
    z = np.load(path)
    sel = [j for j, li in enumerate(z["node_idx"]) if index.get((terr, int(li))) in keep]
    np.savez(out / "auxiliaires" / f"neisim-{terr}.npz", valeurs=z["valeurs"][:, sel], node_idx=z["node_idx"][sel], n_nodes=z["n_nodes"], times=z["times"])
shutil.copy2(REPO.parents[1] / "meandre" / cfg["data"]["recession_targets"], out / "cibles-rivieres.csv")
(out / "bench-folds").mkdir(exist_ok=True)
for f in Path(cfg["data"]["bench_folds"]).glob("c9_*.csv"):
    shutil.copy2(f, out / "bench-folds" / f.name)
print(f"{nodes.size} tronçons en amont, écrits dans {out}")
