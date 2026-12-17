"""Comparaison appariée au GRU témoin, station par station, sur les stations jamais vues des deux modèles.

Le GRU témoin (`lstm-benchmark/gru256-pli*.npz`) a ses propres plis : une station compte si elle est écartée du pli du modèle de graphe ET écartée d'un pli du GRU. Les deux modèles sont jugés par la même `validation_table` (sept termes du banc), sur la même période de validation, avec les mêmes seuils de pointe (quantile des débits observés de la période d'entraînement) et les mêmes débits observés (`stations.npz`). Crue : terme des pointes. Étiage : étiage d'été plus soutien.

Usage : compare_witness.py config run --fold k --epoch e --witness-dir DIR [--data-root R]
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
ap.add_argument("run")
ap.add_argument("--fold", required=True)
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--witness-dir", required=True)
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

# GRU témoin : débit simulé de chaque station pris dans le pli où elle est écartée
q_w = np.full((i_end - i_val, len(ids)), np.nan)
witness_held = np.zeros(len(ids), bool)
for f in sorted(Path(args.witness_dir).glob("gru256-pli*.npz")):
    z = np.load(f, allow_pickle=True)
    zd = pd.DatetimeIndex(z["dates"])
    pos = {str(s): k for k, s in enumerate(z["station_ids"])}
    j0 = zd.searchsorted(dates[i_val])
    assert zd[j0] == dates[i_val] and zd[j0 + i_end - i_val - 1] == dates[i_end - 1]
    for s, sid in enumerate(ids):
        k = pos.get(sid)
        if k is not None and z["held_out"][k]:
            q_w[:, s] = z["q_sim"][j0:j0 + i_end - i_val, k]
            witness_held[s] = True
tab_w = validation_table(torch.tensor(q_obs[i_val:i_end]), torch.tensor(q_w), doy, thresholds, ids)

tab_m = pd.read_csv(Path(args.run) / f"validation-e{args.epoch:02d}.csv", index_col=0)
terms = [c for c in tab_m.columns if c != "ecartee"]
held = tab_m["ecartee"].astype(bool).to_numpy() & witness_held
ok = held & np.isfinite(tab_m[terms].sum(axis=1).to_numpy()) & np.isfinite(tab_w[terms].sum(axis=1).to_numpy())
m, t = tab_m.loc[ok, terms], tab_w.loc[ok, terms]
groups = {"perte": terms, "crue (pointes)": ["pointes"], "etiage (etiage_ete + soutien)": ["etiage_ete", "soutien"]} | {k: [k] for k in terms}
rows = []
for name, cols in groups.items():
    a, b = m[cols].sum(axis=1), t[cols].sum(axis=1)
    rows.append({"grandeur": name, "graphe": round(float(a.mean()), 3), "gru_temoin": round(float(b.mean()), 3), "ecart_median_par_station": round(float((a - b).median()), 3), "part_stations_graphe_meilleur": round(float((a < b).mean()), 2)})
out = pd.DataFrame(rows)
print(f"pli {args.fold}, époque {args.epoch}, {p['val_start']} à {p['val_end']} : {int(ok.sum())} stations jamais vues des deux modèles (écartées du pli : {int(tab_m['ecartee'].sum())}, dont écartées d'un pli du GRU : {int(held.sum())}) ; perte du banc, moyenne des stations, plus bas = meilleur")
print(out.to_string(index=False))
out.to_csv(Path(args.run) / f"temoin-e{args.epoch:02d}.csv", index=False)
pd.concat([m.add_prefix("graphe_"), t.add_prefix("gru_")], axis=1).to_csv(Path(args.run) / f"temoin-stations-e{args.epoch:02d}.csv")  # par station, pour regrouper les plis
