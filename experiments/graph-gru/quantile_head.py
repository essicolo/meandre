"""Tête de quantiles du modèle de graphe, sur le débit simulé gelé.

La médiane est le débit simulé ; la tête (`meandre.utils.quantile_head.QuantileHead`) prédit des écarts monotones autour d'elle, dont la largeur dépend des attributs du tronçon et du débit du jour. Entraînement : perte de quantiles (pinball) sur les stations d'entraînement du pli, période d'entraînement, débits divisés par le débit moyen observé de chaque station pour qu'une grande rivière ne domine pas. Jugement : couverture de chaque quantile et de l'intervalle à 90 % sur les stations écartées, période de validation, jours mesurés. La tête lit les attributs de tous les tronçons : elle s'applique à la passe provinciale.

Usage : quantile_head.py config series.npz fold_csv out.pt [--data-root R] [--cross-fold series2.npz fold2.csv ...]

Avec `--cross-fold`, la tête s'ajuste sur les erreurs de stations jamais vues : chaque station prend la série du pli où elle est écartée (le premier couple et les suivants), la tête s'ajuste sur la période d'entraînement de ces stations et se juge sur leur période de validation. Ce sont les erreurs d'un tronçon non jaugé, celles que la passe provinciale doit couvrir.
"""
import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meandre.training.loss import quantile_loss  # noqa: E402
from meandre.utils.quantile_head import QuantileHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("series")
ap.add_argument("fold_csv")
ap.add_argument("out")
ap.add_argument("--data-root", default="")
ap.add_argument("--cross-fold", nargs="*", default=[])  # couples supplémentaires série, fichier de validation
args = ap.parse_args()
cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
qc = cfg["quantile"]
root = Path(args.data_root or cfg["data"]["root"])
p = cfg["period"]
st = np.load(root / "stations.npz", allow_pickle=True)
ids = [str(s) for s in st["station_ids"]]
static = np.load(root / "static.npy").astype(np.float64)
mean, std = static.mean(0), static.std(0) + 1e-6  # normalisation sur tous les tronçons, gardée avec la tête
x_st = torch.tensor((static[st["station_idx"]] - mean) / std, dtype=torch.float32)
z = np.load(args.series, allow_pickle=True)
assert [str(s) for s in z["station_ids"]] == ids
d = pd.DatetimeIndex(z["dates"])
held = pd.read_csv(args.fold_csv, index_col=0)["ecartee"].astype(bool).reindex(ids).to_numpy()
train = (d >= p["train_start"]) & (d <= p["train_end"])
val = (d >= p["val_start"]) & (d <= p["val_end"])
q_obs, q_sim = z["q_obs"].astype(np.float64), z["q_sim"].astype(np.float64)
cross = bool(args.cross_fold)
if cross:
    q_sim = np.where(held[None, :], q_sim, np.nan)
    pairs = list(zip(args.cross_fold[0::2], args.cross_fold[1::2]))
    for series_k, csv_k in pairs:
        zk = np.load(series_k, allow_pickle=True)
        assert [str(s) for s in zk["station_ids"]] == ids and np.array_equal(zk["dates"], z["dates"])
        hk = pd.read_csv(csv_k, index_col=0)["ecartee"].astype(bool).reindex(ids).to_numpy()
        q_sim = np.where(hk[None, :] & ~held[None, :], zk["q_sim"].astype(np.float64), q_sim)
        held = held | hk
scale = np.nanmean(np.where(train[:, None], q_obs, np.nan), axis=0)
scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
taus = torch.tensor(qc["taus"], dtype=torch.float32)
torch.manual_seed(cfg["training"]["seed"])
head = QuantileHead(n_spatial_params=static.shape[1], hidden=qc["hidden"], taus=tuple(qc["taus"]))
opt = torch.optim.Adam(head.parameters(), lr=qc["lr"])
fit = (held if cross else ~held) & np.isfinite(q_sim[train]).any(0)
y = torch.tensor(q_obs[train][:, fit] / scale[fit], dtype=torch.float32)
mu = torch.tensor(q_sim[train][:, fit] / scale[fit], dtype=torch.float32)
ok = torch.isfinite(y) & torch.isfinite(mu)
mu = torch.nan_to_num(mu)
for it in range(qc["iterations"]):
    q = mu.unsqueeze(-1) + head(x_st[fit], mu)
    loss = quantile_loss(y[ok], q[ok], taus)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 100 == 0 or it == qc["iterations"] - 1:
        print(f"itération {it} : perte de quantiles {loss.item():.4f}")


def coverage(mask_st, window):
    yv = torch.tensor(q_obs[window][:, mask_st] / scale[mask_st], dtype=torch.float32)
    mv = torch.tensor(q_sim[window][:, mask_st] / scale[mask_st], dtype=torch.float32)
    okv = torch.isfinite(yv) & torch.isfinite(mv)
    with torch.no_grad():
        qv = torch.nan_to_num(mv).unsqueeze(-1) + head(x_st[mask_st], torch.nan_to_num(mv))
    below = (yv.unsqueeze(-1) <= qv)[okv].float().mean(0).numpy()
    t = list(qc["taus"])
    inside = float(((yv >= qv[..., t.index(0.05)]) & (yv <= qv[..., t.index(0.95)]))[okv].float().mean())
    return below, inside, int(mask_st.sum())


rows = []
for name, mask, window in (("ajustement, periode d'entrainement", fit, train), ("ecartees, periode de validation", held & np.isfinite(q_sim[val]).any(0), val)):
    below, inside, n = coverage(mask, window)
    rows.append({"stations": name, "n": n, **{f"sous_q{t:g}": round(float(b), 3) for t, b in zip(qc["taus"], below)}, "dans_intervalle_90": round(inside, 3)})
print("Part des observations sous chaque quantile (idéal : le niveau du quantile), et dans l'intervalle de 0,05 à 0,95 (idéal 0,90)")
print(pd.DataFrame(rows).to_string(index=False))
torch.save({"state_dict": head.state_dict(), "static_mean": mean, "static_std": std, "taus": qc["taus"], "hidden": qc["hidden"]}, args.out)
