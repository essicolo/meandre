"""Lecture de la grille de sensibilité : pour chaque sortie du champ multipliée par 0,8 et par 1,2, écart à la référence de la perte d'évaluation 2022-2024 et de ses termes, et KGE médian par station.

Usage : python experiments/sensitivity-1125/analyse.py <dossier des q-*.npz> [sortie.csv]
Perte : cinq termes de débit pondérés comme la recette du 21 novembre (KGE 1,0, biais de volume 0,5, écart quadratique des logarithmes 0,3, étiage 1,0, soutien d'étiage 1,0), moyenne des stations d'au moins 60 jours observés.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from meandre.training import loss as L

TERMS = {"kge": (1.0, L.differentiable_kge_loss), "pbias": (0.5, L.differentiable_pbias_loss), "log_mse": (0.3, L.differentiable_log_mse_loss), "etiage": (1.0, L.differentiable_low_flow_loss), "fdc_bas": (1.0, L.differentiable_fdc_low_loss)}


def score(path):
    z = np.load(path, allow_pickle=True)
    sim, obs = z["q_sim"].astype(np.float32), z["q_obs"].astype(np.float32)
    row = {k: [] for k in TERMS}
    kges = []
    for j in range(sim.shape[1]):
        v = np.isfinite(sim[:, j]) & np.isfinite(obs[:, j])
        if v.sum() < 60:
            continue
        o, s = torch.tensor(obs[v, j]), torch.tensor(sim[v, j])
        for k, (w, f) in TERMS.items():
            row[k].append(w * float(f(o, s)))
        kges.append(1.0 - float(L.differentiable_kge_loss(o, s)))
    out = {k: float(np.mean(x)) for k, x in row.items()}
    out["perte"] = sum(out[k] for k in TERMS)
    out["kge_median"] = float(np.median(kges))
    return out


folder = Path(sys.argv[1])
rows = []
for p in sorted(folder.glob("q-*.npz")):
    name = p.stem[2:]
    output, factor = (name.rsplit("-x", 1) + [None])[:2] if name != "base" else ("base", None)
    rows.append({"variante": name, "sortie": output, "facteur": float(factor) if factor else 1.0, **score(p)})
df = pl.DataFrame(rows)
base = df.filter(pl.col("variante") == "base").row(0, named=True)
df = df.with_columns([(pl.col(c) - base[c]).alias(f"ecart_{c}") for c in ["perte", "etiage", "kge", "kge_median"]])
wide = (
    df.filter(pl.col("variante") != "base")
    .pivot(on="facteur", index="sortie", values="ecart_perte")
    .rename({"0.8": "ecart_perte_x0.8", "1.2": "ecart_perte_x1.2"})
    .with_columns((pl.col("ecart_perte_x0.8").abs() + pl.col("ecart_perte_x1.2").abs()).alias("sensibilite"))
    .sort("sensibilite", descending=True)
)
pl.Config.set_tbl_rows(80)
print(f"référence : perte 2022-2024 {base['perte']:.4f}, KGE médian {base['kge_median']:.4f}")
print(wide)
if len(sys.argv) > 2:
    df.write_csv(sys.argv[2])
