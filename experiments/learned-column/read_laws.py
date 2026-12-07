"""Lit les lois apprises par la colonne à trois stocks : relations flux-état émergentes à l'échelle du bassin, tirées d'une simulation du modèle entraîné.

Usage : python read_laws.py <entrees-territoire.npz> <modele-territoire.pt> <sortie.npz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fit_basins import BasinModel

torch.set_num_threads(1)
D = np.load(sys.argv[1], allow_pickle=True)
dates = pd.DatetimeIndex(D["dates"])
W = torch.tensor(D["basin_weights"])
area = ((W > 0).float() * torch.tensor(D["area_km2"])[None, :]).sum(1)
apport = torch.tensor(D["apport"]) @ W.T
etp = (torch.tensor(D["etp"]) @ W.T).clamp(min=0.0)
temp = torch.tensor(D["tmean"]) @ W.T
attr = W @ torch.tensor(D["attributes"])
attr = torch.cat([attr, torch.log(area)[:, None]], dim=1)
attr = (attr - attr.mean(0)) / attr.std(0).clamp(min=1e-6)
model = BasinModel(attr.shape[1])
model.load_state_dict(torch.load(sys.argv[2]))
with torch.no_grad():
    latent = model.encoder(attr)
    out, _ = model.column.run(model.column.initial_state(apport.shape[1]), apport, etp, temp, latent, torch.zeros_like(apport), keep_states=True)
    weights = model.column.column_weights(latent)
    cap = model.column.capacities(latent)
    kernel = torch.softmax(model.kernel_head(latent), dim=-1)
np.savez_compressed(sys.argv[3], dates=D["dates"], apport=apport.numpy(), etp=etp.numpy(), temp=temp.numpy(), weights=weights.numpy(), capacities=cap.numpy(), kernel=kernel.numpy(), **{k: v.numpy() for k, v in out.items()})
z = np.asarray(dates >= "2003-01-01")
S = out["storage"].numpy()[z]
f = {k: v.numpy()[z] for k, v in out.items() if k != "storage"}
ap, ep = apport.numpy()[z], etp.numpy()[z]
month = dates[z].month.to_numpy()
print("capacités apprises par colonne (mm), médiane des bassins, colonnes triées par capacité racinaire :")
c = cap.numpy(); order = np.argsort(c[..., 0], axis=1)
for name, i in (("zone racinaire", 0), ("versant", 1), ("nappe", 2)):
    print(f"  {name} :", np.round(np.median(np.take_along_axis(c[..., i], order, 1), 0), 0), "| poids :", np.round(np.median(np.take_along_axis(weights.numpy(), order, 1), 0), 2))
print("noyau de routage (part par jour de retard, médiane) :", np.round(np.median(kernel.numpy(), 0), 2))
print("stocks du bassin (mm), 10e, 50e et 90e centiles : racinaire", np.round(np.quantile(S[..., 0], [0.1, 0.5, 0.9]), 0), "versant", np.round(np.quantile(S[..., 1], [0.1, 0.5, 0.9]), 0), "nappe", np.round(np.quantile(S[..., 2], [0.1, 0.5, 0.9]), 0))


def binned(x, y, mask, n=8):
    x, y = x[mask], y[mask]
    edges = np.quantile(x, np.linspace(0, 1, n + 1))
    return [(float(np.median(x[(x >= a) & (x <= b)])), float(np.median(y[(x >= a) & (x <= b)]))) for a, b in zip(edges[:-1], edges[1:]) if ((x >= a) & (x <= b)).sum() > 20]


rain = ap > 5.0
prev = np.concatenate([S[:1, :, 0], S[:-1, :, 0]])
for label, m in (("mai-octobre", (month >= 5) & (month <= 10)), ("novembre-avril", (month <= 4) | (month >= 11))):
    mm = rain & m[:, None]
    print(f"part de l'apport ruisselée le jour même selon le stock racinaire de la veille (jours de plus de 5 mm, {label}) :", " ; ".join(f"{a:.0f} mm : {b:.2f}" for a, b in binned(prev, f["q_fast"] / np.clip(ap, 1e-6, None), mm)))
dry = (ep > 1.0)
print("ETR sur ETP selon le stock racinaire de la veille (jours d'ETP > 1 mm) :", " ; ".join(f"{a:.0f} mm : {b:.2f}" for a, b in binned(prev, f["etr"] / np.clip(ep, 1e-6, None), dry)))
for name, i, flux in (("versant", 1, f["q_interflow"] + f["recharge"]), ("nappe", 2, f["q_base"])):
    s_prev = np.concatenate([S[:1, :, i], S[:-1, :, i]])
    ok = (flux > 1e-4) & (s_prev > 1e-2)
    slope = np.polyfit(np.log(s_prev[ok]), np.log(flux[ok]), 1)[0]
    print(f"vidange du {name if i == 1 else 'de la ' + name} : exposant n de Q = c S^n (pente log-log) {slope:.2f} ; temps de vidange S/Q médian {np.median(s_prev[ok] / flux[ok]):.0f} j ; par niveau de stock :", " ; ".join(f"{a:.0f} mm : {a / max(b, 1e-9):.0f} j" for a, b in binned(s_prev, flux, ok, 6)))
print(f"part hypodermique de la vidange du versant : {float(f['q_interflow'].sum() / (f['q_interflow'] + f['recharge']).sum()):.2f}")
