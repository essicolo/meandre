"""Perte par station du modèle de graphe d'un pli du banc et du GRU témoin, sur les stations jamais vues des deux, période de validation.

Même jugement que `compare_witness.py` (sept termes de `validation_table`, mêmes débits observés, mêmes seuils de pointe), mais le GRU témoin est lu dans un seul fichier de débits où chaque station vient du pli qui l'a écartée, avec la liste de ses stations écartées. Sortie : une ligne par station, perte du graphe et du GRU, pour que l'écart apparié se recalcule hors de meandre.

Usage : unseen_witness_table.py config validation.csv gru_series.npz gru_held.csv out.csv [--data-root R]
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "learned-column"))
from fit_basins import validation_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("validation")
ap.add_argument("gru_series")
ap.add_argument("gru_held")
ap.add_argument("out")
ap.add_argument("--data-root", default="")
args = ap.parse_args()
cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
root = Path(args.data_root or cfg["data"]["root"])
p, w = cfg["period"], cfg["loss"]
st = np.load(root / "stations.npz", allow_pickle=True)
dates = pd.DatetimeIndex(np.load(root / "dates.npy"))
ids = [str(s) for s in st["station_ids"]]
q_obs = st["q_obs"].astype(np.float64)
i_train, i_train_end = dates.searchsorted(pd.Timestamp(p["train_start"])), dates.searchsorted(pd.Timestamp(p["train_end"]), side="right")
i_val, i_end = dates.searchsorted(pd.Timestamp(p["val_start"])), dates.searchsorted(pd.Timestamp(p["val_end"]), side="right")
thresholds = []
for s in range(len(ids)):
    qq = q_obs[i_train:i_train_end, s]
    qq = qq[np.isfinite(qq)]
    thresholds.append(float(np.quantile(qq, w["peak_quantile"])) if qq.size > w["min_valid_days"] else float("inf"))
thresholds = torch.tensor(thresholds, dtype=torch.float64)
doy = torch.tensor(dates[i_val:i_end].dayofyear.to_numpy())
z = np.load(args.gru_series, allow_pickle=True)
assert [str(s) for s in z["station_ids"]] == ids
zd = pd.DatetimeIndex(z["dates"])
j0 = zd.searchsorted(dates[i_val])
assert zd[j0] == dates[i_val] and zd[j0 + i_end - i_val - 1] == dates[i_end - 1]
tab_w = validation_table(torch.tensor(q_obs[i_val:i_end]), torch.tensor(z["q_sim"][j0:j0 + i_end - i_val].astype(np.float64)), doy, thresholds, ids)
tab_m = pd.read_csv(args.validation, index_col=0)
terms = [c for c in tab_m.columns if c != "ecartee"]
gru_held = pd.read_csv(args.gru_held, index_col=0)["ecartee"].astype(bool).reindex(ids).to_numpy()
graph_loss, gru_loss = tab_m.loc[ids, terms].sum(axis=1).to_numpy(), tab_w.loc[ids, terms].sum(axis=1).to_numpy()
held = tab_m.loc[ids, "ecartee"].astype(bool).to_numpy() & gru_held & np.isfinite(graph_loss) & np.isfinite(gru_loss)
out = pd.DataFrame({"station": ids, "graph_loss": graph_loss, "gru_loss": gru_loss})[held]
out.to_csv(args.out, index=False)
print(f"{args.out} : {held.sum()} stations jamais vues des deux modèles, {p['val_start']} à {p['val_end']} ; perte médiane graphe {np.median(out.graph_loss):.3f}, GRU {np.median(out.gru_loss):.3f}, écart apparié médian GRU moins graphe {np.median(out.gru_loss - out.graph_loss):.3f}, GRU meilleur sur {np.mean(out.gru_loss < out.graph_loss):.2f}")
