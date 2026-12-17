"""Applique une tête de quantiles ajustée (`quantile_head.py`) aux débits simulés aux stations, pour une période donnée.

La médiane est le débit simulé ; la tête rend six écarts monotones autour d'elle, calculés comme à l'ajustement : débits divisés par le débit moyen observé de chaque station sur la période d'entraînement, attributs du tronçon de la station normalisés par la moyenne et l'écart-type gardés avec la tête. Sortie : les écarts en m³/s, à ajouter au débit simulé, dans la forme `q_quantiles` (jours, stations, niveaux) des fichiers de débits de meandre.

Usage : apply_quantile_head.py config head.pt series.npz out.npz --start AAAA-MM-JJ --end AAAA-MM-JJ [--data-root R]
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meandre.utils.quantile_head import QuantileHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("head")
ap.add_argument("series")
ap.add_argument("out")
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--data-root", default="")
args = ap.parse_args()
cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
root = Path(args.data_root or cfg["data"]["root"])
p = cfg["period"]
saved = torch.load(args.head, weights_only=False)
st = np.load(root / "stations.npz", allow_pickle=True)
ids = [str(s) for s in st["station_ids"]]
static = np.load(root / "static.npy").astype(np.float64)
x_st = torch.tensor((static[st["station_idx"]] - saved["static_mean"]) / saved["static_std"], dtype=torch.float32)
z = np.load(args.series, allow_pickle=True)
assert [str(s) for s in z["station_ids"]] == ids, "stations du fichier de débits et de la racine des données différentes"
d = pd.DatetimeIndex(z["dates"])
q_obs, q_sim = z["q_obs"].astype(np.float64), z["q_sim"].astype(np.float64)
train = (d >= p["train_start"]) & (d <= p["train_end"])
scale = np.nanmean(np.where(train[:, None], q_obs, np.nan), axis=0)
scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
head = QuantileHead(n_spatial_params=static.shape[1], hidden=saved["hidden"], taus=tuple(saved["taus"]))
head.load_state_dict(saved["state_dict"])
window = (d >= args.start) & (d <= args.end)
mu = torch.nan_to_num(torch.tensor(q_sim[window] / scale, dtype=torch.float32))
with torch.no_grad():
    offsets = head(x_st, mu).numpy() * scale[None, :, None]
np.savez_compressed(args.out, dates=z["dates"][window], station_ids=np.array(ids), q_sim=z["q_sim"][window], q_obs=z["q_obs"][window], q_quantiles=offsets.astype(np.float32), taus=np.array(saved["taus"]))
print(f"{args.out} : {int(window.sum())} jours, {len(ids)} stations, niveaux {saved['taus']}")
