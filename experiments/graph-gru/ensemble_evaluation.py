"""Évaluation de plusieurs séries de débit aux stations, dont les six membres de l'ensemble Hydrotel, sur les mêmes stations, les mêmes jours et la même perte.

Perte : les sept termes de `validation_table` (banc de colonne), seuils de pointe au quantile des débits observés de la période d'entraînement. Chaque modèle est comparé à la référence (la première série) station par station : écart médian de la perte et part des stations où la référence fait mieux. Grandeurs de régime comme `final_evaluation.py`.

Les membres d'Hydrotel viennent d'un parquet (date, station, member, q) écrit par `meandre-analyse/data.py::hydrotel_discharge` ; la moyenne des membres est ajoutée comme un modèle.

Usage : ensemble_evaluation.py config out_dir --start 2022-01-01 --end 2024-12-31 --series graphe=a.npz physique=b.npz [--hydrotel-parquet h.parquet] [--held-csv validation.csv] [--data-root R]
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "learned-column"))
from fit_basins import validation_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("out_dir")
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--series", nargs="+", required=True)  # nom=chemin.npz (q_sim, dates, station_ids)
ap.add_argument("--hydrotel-parquet", default="")
ap.add_argument("--held-csv", default="")  # validation d'un pli : seules les stations de la colonne « ecartee » sont jugées
ap.add_argument("--data-root", default="")
args = ap.parse_args()
cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
root = Path(args.data_root or cfg["data"]["root"])
p, w = cfg["period"], cfg["loss"]
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

st = np.load(root / "stations.npz", allow_pickle=True)
dates = pd.DatetimeIndex(np.load(root / "dates.npy"))
ids = [str(s) for s in st["station_ids"]]
q_obs_all = st["q_obs"].astype(np.float64)
i_train, i_train_end = dates.searchsorted(pd.Timestamp(p["train_start"])), dates.searchsorted(pd.Timestamp(p["train_end"]), side="right")
i0, i1 = dates.searchsorted(pd.Timestamp(args.start)), dates.searchsorted(pd.Timestamp(args.end), side="right")
days = dates[i0:i1]
q_obs = q_obs_all[i0:i1]
recon = st["reconstructed"][i0:i1].astype(bool)

models = {}
for item in args.series:
    name, path = item.split("=", 1)
    z = np.load(path, allow_pickle=True)
    assert [str(s) for s in z["station_ids"]] == ids, f"{name} : stations dans un autre ordre"
    j = pd.DatetimeIndex(z["dates"]).get_indexer(days)
    assert (j >= 0).all(), f"{name} : série incomplète sur la période"
    models[name] = z["q_sim"][j].astype(np.float64)
reference = next(iter(models))
if args.hydrotel_parquet:
    h = pl.read_parquet(args.hydrotel_parquet).filter(pl.col("date").is_between(days[0].date(), days[-1].date()))
    members = sorted(h["member"].unique().to_list())
    pos = {s: k for k, s in enumerate(ids)}
    t_pos = {d: k for k, d in enumerate(days.date)}
    stack = []
    for m in members:
        hm = h.filter(pl.col("member") == m)
        arr = np.full_like(q_obs, np.nan)
        r = np.array([t_pos.get(d, -1) for d in hm["date"].to_list()])
        c = np.array([pos.get(s, -1) for s in hm["station"].to_list()])
        ok = (r >= 0) & (c >= 0)
        arr[r[ok], c[ok]] = hm["q"].to_numpy()[ok]
        models[f"hydrotel_{m}"] = arr
        stack.append(arr)
    models["hydrotel_moyenne"] = np.mean(stack, axis=0)
print(f"période jugée {days[0].date()} à {days[-1].date()}, {days.size} jours ; référence : {reference} ; modèles : {', '.join(models)}")

thresholds = []
for s in range(len(ids)):
    qq = q_obs_all[i_train:i_train_end, s]
    qq = qq[np.isfinite(qq)]
    thresholds.append(float(np.quantile(qq, w["peak_quantile"])) if qq.size > w["min_valid_days"] else float("inf"))
thresholds = torch.tensor(thresholds, dtype=torch.float64)
doy = torch.tensor(days.dayofyear.to_numpy())
present = {k: np.isfinite(v).all(0) for k, v in models.items()}
tables = {k: validation_table(torch.tensor(q_obs), torch.tensor(np.nan_to_num(v, nan=0.0)), doy, thresholds, ids) for k, v in models.items()}
terms = list(tables[reference].columns)
common = np.logical_and.reduce([present[k] & np.isfinite(t[terms].sum(axis=1).to_numpy()) for k, t in tables.items()])
if args.held_csv:
    common &= pd.read_csv(args.held_csv, index_col=0)["ecartee"].astype(bool).reindex(ids).fillna(False).astype(bool).to_numpy()
print(f"stations communes, série complète et perte finie pour tous les modèles : {int(common.sum())}")
pd.concat([t.add_prefix(f"{k}_") for k, t in tables.items()], axis=1).to_csv(out_dir / "perte-stations.csv")
groups = {"perte": terms, "pointes": ["pointes"], "etiage (etiage_ete + soutien)": ["etiage_ete", "soutien"], "synchronisme": ["synchronisme"], "volume": ["volume"], "variations": ["variations"]}
ref_sum = {g: tables[reference].loc[common, cols].sum(axis=1) for g, cols in groups.items()}
rows = []
for k, t in tables.items():
    row = {"modele": k}
    for g, cols in groups.items():
        a = t.loc[common, cols].sum(axis=1)
        row[g] = round(float(a.median()), 3)
    a = t.loc[common, terms].sum(axis=1)
    row[f"{reference}_moins_modele"] = round(float((ref_sum["perte"] - a).median()), 3)
    row[f"part_{reference}_meilleur"] = round(float((ref_sum["perte"] < a).mean()), 2)
    rows.append(row)
loss_tab = pd.DataFrame(rows)
print("Perte des sept termes et de ses groupes, médiane des stations communes (plus bas = meilleur) ; écart apparié médian de la perte entre la référence et chaque modèle, et part des stations où la référence fait mieux")
print(loss_tab.to_string(index=False))
loss_tab.to_csv(out_dir / "perte.csv", index=False)

months, years = days.month.to_numpy(), days.year.to_numpy()


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (s.std() / o.std() - 1.0) ** 2 + (s.mean() / o.mean() - 1.0) ** 2)


def regime(o, s, rec):
    ok = np.isfinite(o) & np.isfinite(s)
    if ok.sum() < 300:
        return {}
    out = {"kge": kge(o[ok], s[ok]), "volume": s[ok].mean() / o[ok].mean()}
    peaks, lows = [], []
    for y in np.unique(years):
        m = (years == y) & ok
        if m.sum() < 250:
            continue
        peaks.append((np.max(np.where(m, s, -np.inf)), np.max(np.where(m, o, -np.inf))))
        summer = (years == y) & np.isin(months, [6, 7, 8, 9])
        o7 = pd.Series(np.where(summer & ok, o, np.nan)).rolling(7).mean().to_numpy()
        s7 = pd.Series(np.where(summer & ok, s, np.nan)).rolling(7).mean().to_numpy()
        if np.isfinite(o7).sum() > 30:
            lows.append((np.nanmin(s7), np.nanmin(o7)))
    if peaks:
        out["crue_max_annuel"] = np.mean([a for a, _ in peaks]) / np.mean([b for _, b in peaks])
    if lows:
        out["etiage_q7min_ete"] = np.mean([a for a, _ in lows]) / max(np.mean([b for _, b in lows]), 1e-6)
    wint = ok & np.isin(months, [12, 1, 2]) & ~rec
    if wint.sum() > 30:
        out["hiver_mesure"] = s[wint].mean() / o[wint].mean()
    return out


reg = pd.DataFrame([{"station": sid, "modele": k, **regime(q_obs[:, s], v[:, s], recon[:, s])} for k, v in models.items() for s, sid in enumerate(ids) if common[s]])
reg.to_csv(out_dir / "regimes-stations.csv", index=False)
reg_tab = reg.groupby("modele", sort=False)[["kge", "volume", "crue_max_annuel", "etiage_q7min_ete", "hiver_mesure"]].median().round(3)
reg_tab["stations_hiver"] = reg.groupby("modele", sort=False)["hiver_mesure"].count()
print("Grandeurs de régime, médiane des stations communes ; rapports simulé sur observé (1 = juste)")
print(reg_tab.to_string())
reg_tab.to_csv(out_dir / "regimes.csv")
