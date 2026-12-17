"""Évaluation finale sur une période jamais utilisée : modèle de graphe, modèle physique provincial et Hydrotel, mêmes stations, mêmes jours mesurés, même perte.

Perte : les sept termes de `validation_table` (banc de colonne), seuils de pointe au quantile des débits observés de la période d'entraînement de chaque station. Grandeurs de régime par station, rapport simulé sur observé aux jours mesurés : crue (débit maximal annuel moyen, écart de date du maximum), étiage (minimum annuel du débit moyen sur 7 jours de juin à septembre), hiver (débit moyen de décembre à février sur les jours mesurés, les jours reconstitués sous glace écartés). Quantiles : part des observations dans l'intervalle de 0,05 à 0,95 par saison et pour les hautes eaux.

Hydrotel : un tronçon par station, apparié par son numéro PHYSITEL ; la station est écartée si l'aire drainée d'Hydrotel s'écarte de plus de la tolérance de l'aire du graphe.

Usage : final_evaluation.py config graph_series.npz physical.npz hydrotel.nc quantile_head.pt out_dir --start 2022-01-01 --end 2024-10-30 [--data-root R] [--area-tolerance 0.1] [--held-csv validation.csv]
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "learned-column"))
from fit_basins import validation_table  # noqa: E402
from meandre.utils.quantile_head import QuantileHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("graph_series")
ap.add_argument("physical")
ap.add_argument("hydrotel")
ap.add_argument("quantile_head")
ap.add_argument("out_dir")
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--data-root", default="")
ap.add_argument("--area-tolerance", type=float, default=0.1)
ap.add_argument("--held-csv", default="")  # validation d'un pli : seules les stations de la colonne « ecartee » sont jugées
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
print(f"période jugée {days[0].date()} à {days[-1].date()}, {days.size} jours, {len(ids)} stations")

# Modèle de graphe : passe provinciale, débit aux stations
zg = np.load(args.graph_series, allow_pickle=True)
assert [str(s) for s in zg["station_ids"]] == ids
jg = pd.DatetimeIndex(zg["dates"]).get_indexer(days)
assert (jg >= 0).all(), "série du graphe incomplète sur la période"
q_graph = zg["q_sim"][jg].astype(np.float64)
assert np.isfinite(q_graph).all(), "série du graphe incomplète sur la période"

# Modèle physique provincial : série enregistrée avec sa tête de quantiles
z = np.load(args.physical, allow_pickle=True)
assert [str(s) for s in z["station_ids"]] == ids
zd = pd.DatetimeIndex(z["dates"])
j = zd.get_indexer(days)
assert (j >= 0).all(), "série du modèle physique incomplète sur la période"
q_phys = z["q_sim"][j].astype(np.float64)
phys_taus = [round(float(t), 3) for t in z["quantile_taus"]]
q_phys_quant = q_phys[..., None] + z["q_quantiles"][j].astype(np.float64)  # écarts enregistrés autour de la médiane

# Hydrotel : tronçon de même numéro PHYSITEL, aire drainée comparée à celle du graphe
graph = np.load(root / "graph.npz", allow_pickle=True)
n_nodes = graph["topo_order"].size
upstream = graph["area_km2_local"].astype(np.float64).copy()
src, dst = graph["edge_index"]
rank = np.empty(n_nodes, np.int64)
rank[graph["topo_order"]] = np.arange(n_nodes)
for e in np.argsort(rank[src], kind="stable"):
    upstream[dst[e]] += upstream[src[e]]
sidx = st["station_idx"].astype(np.int64)
h_ids = [f"{graph['territory'][k].upper()}{int(graph['local_node_id'][k]):05d}" for k in sidx]
h = xr.open_dataset(args.hydrotel)
pos = {str(s): k for k, s in enumerate(h["station_id"].values)}
h_cols = [pos.get(s, -1) for s in h_ids]
h_area = np.array([float(h["drainage_area"].values[c]) if c >= 0 else np.nan for c in h_cols])
area_ratio = h_area / upstream[sidx]
h_ok = np.isfinite(area_ratio) & (np.abs(area_ratio - 1.0) <= args.area_tolerance)
ht = pd.DatetimeIndex(h["time"].values)
assert ht[0] <= days[0] and ht[-1] >= days[-1], f"Hydrotel couvre {ht[0].date()} à {ht[-1].date()}"
cols_ok = [c for c, k in zip(h_cols, h_ok) if k]
block = h["Dis"].isel(station=cols_ok).sel(time=slice(days[0], days[-1])).transpose("time", "station").values.astype(np.float64)
q_hyd = np.full_like(q_obs, np.nan)
q_hyd[:, np.flatnonzero(h_ok)] = block
h.close()
print(f"Hydrotel : {int(np.isfinite(area_ratio).sum())} tronçons trouvés, {int(h_ok.sum())} à moins de {args.area_tolerance:.0%} de l'aire drainée du graphe ; rapport des aires, médiane {np.nanmedian(area_ratio):.3f}")
pd.DataFrame({"hydrotel_id": h_ids, "aire_hydrotel_km2": h_area, "aire_graphe_km2": upstream[sidx], "retenue": h_ok}, index=ids).to_csv(out_dir / "appariement-hydrotel.csv")

# Perte des sept termes, par station
thresholds = []
for s in range(len(ids)):
    qq = q_obs_all[i_train:i_train_end, s]
    qq = qq[np.isfinite(qq)]
    thresholds.append(float(np.quantile(qq, w["peak_quantile"])) if qq.size > w["min_valid_days"] else float("inf"))
thresholds = torch.tensor(thresholds, dtype=torch.float64)
doy = torch.tensor(days.dayofyear.to_numpy())
models = {"graphe": q_graph, "physique": q_phys, "hydrotel": q_hyd}
tables = {k: validation_table(torch.tensor(q_obs), torch.tensor(np.nan_to_num(v, nan=0.0)), doy, thresholds, ids) for k, v in models.items()}  # stations sans Hydrotel écartées par `common`
terms = list(tables["graphe"].columns)
common = h_ok.copy()
for t in tables.values():
    common &= np.isfinite(t[terms].sum(axis=1).to_numpy())
if args.held_csv:
    common &= pd.read_csv(args.held_csv, index_col=0)["ecartee"].astype(bool).reindex(ids).fillna(False).to_numpy()
print(f"stations communes aux trois modèles, perte finie : {int(common.sum())}")
pd.concat([t.add_prefix(f"{k}_") for k, t in tables.items()], axis=1).to_csv(out_dir / "perte-stations.csv")
groups = {"perte": terms, "crue (pointes)": ["pointes"], "etiage (etiage_ete + soutien)": ["etiage_ete", "soutien"]} | {k: [k] for k in terms}
rows = []
for name, cols in groups.items():
    a = {k: t.loc[common, cols].sum(axis=1) for k, t in tables.items()}
    rows.append({"grandeur": name, **{k: round(float(v.median()), 3) for k, v in a.items()}, "graphe_moins_physique": round(float((a["graphe"] - a["physique"]).median()), 3), "part_graphe_meilleur_que_physique": round(float((a["graphe"] < a["physique"]).mean()), 2), "graphe_moins_hydrotel": round(float((a["graphe"] - a["hydrotel"]).median()), 3), "part_graphe_meilleur_que_hydrotel": round(float((a["graphe"] < a["hydrotel"]).mean()), 2)})
loss_tab = pd.DataFrame(rows)
print("Perte des sept termes, médiane des stations communes (plus bas = meilleur) ; écart apparié médian par station et part des stations où le graphe fait mieux")
print(loss_tab.to_string(index=False))
loss_tab.to_csv(out_dir / "perte.csv", index=False)

# Grandeurs de régime
months, years = days.month.to_numpy(), days.year.to_numpy()


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (s.std() / o.std() - 1.0) ** 2 + (s.mean() / o.mean() - 1.0) ** 2)


def regime(o, s, rec):
    ok = np.isfinite(o) & np.isfinite(s)
    if ok.sum() < 300:
        return {}
    out = {"kge": kge(o[ok], s[ok]), "volume": s[ok].mean() / o[ok].mean()}
    peaks, lags, lows = [], [], []
    for y in np.unique(years):
        m = (years == y) & ok
        if m.sum() < 250:
            continue
        io, i_s = np.argmax(np.where(m, o, -np.inf)), np.argmax(np.where(m, s, -np.inf))
        peaks.append((s[i_s], o[io]))
        lags.append(i_s - io)
        summer = (years == y) & np.isin(months, [6, 7, 8, 9])
        o7 = pd.Series(np.where(summer & ok, o, np.nan)).rolling(7).mean().to_numpy()
        s7 = pd.Series(np.where(summer & ok, s, np.nan)).rolling(7).mean().to_numpy()
        if np.isfinite(o7).sum() > 30:
            lows.append((np.nanmin(s7), np.nanmin(o7)))
    if peaks:
        out["crue_max_annuel"] = np.mean([a for a, _ in peaks]) / np.mean([b for _, b in peaks])
        out["crue_ecart_date_j"] = float(np.median(lags))
    if lows:
        out["etiage_q7min_ete"] = np.mean([a for a, _ in lows]) / max(np.mean([b for _, b in lows]), 1e-6)
    wint = ok & np.isin(months, [12, 1, 2]) & ~rec
    if wint.sum() > 30:
        out["hiver_mesure"] = s[wint].mean() / o[wint].mean()
    return out


reg = pd.DataFrame([{"station": sid, "modele": k, **regime(q_obs[:, s], v[:, s], recon[:, s])} for k, v in models.items() for s, sid in enumerate(ids) if common[s]])
reg.to_csv(out_dir / "regimes-stations.csv", index=False)
by = {k: reg[reg.modele == k].set_index("station") for k in models}
rows = []
for col in ["kge", "volume", "crue_max_annuel", "crue_ecart_date_j", "etiage_q7min_ete", "hiver_mesure"]:
    both = np.logical_and.reduce([by[k][col].notna() for k in models])
    row = {"grandeur": col, "stations": int(both.sum())}
    for k in models:
        row[k] = round(float(by[k].loc[both, col].median()), 3)
    a, b = by["graphe"].loc[both, col], by["physique"].loc[both, col]
    c = by["hydrotel"].loc[both, col]
    if col == "kge":
        row["part_graphe_plus_pres_que_physique"], row["part_graphe_plus_pres_que_hydrotel"] = round(float((a > b).mean()), 2), round(float((a > c).mean()), 2)
    elif col == "crue_ecart_date_j":
        row["part_graphe_plus_pres_que_physique"], row["part_graphe_plus_pres_que_hydrotel"] = round(float((a.abs() < b.abs()).mean()), 2), round(float((a.abs() < c.abs()).mean()), 2)
    else:
        la = np.abs(np.log(np.clip(a, 1e-6, None)))
        row["part_graphe_plus_pres_que_physique"] = round(float((la < np.abs(np.log(np.clip(b, 1e-6, None)))).mean()), 2)
        row["part_graphe_plus_pres_que_hydrotel"] = round(float((la < np.abs(np.log(np.clip(c, 1e-6, None)))).mean()), 2)
    rows.append(row)
reg_tab = pd.DataFrame(rows)
print("Grandeurs de régime, médiane des stations communes ; rapports simulé sur observé (1 = juste), écart de date en jours (positif = simulé en retard)")
print(reg_tab.to_string(index=False))
reg_tab.to_csv(out_dir / "regimes.csv", index=False)

# Quantiles par régime : tête du graphe appliquée à la passe provinciale, tête du modèle physique enregistrée ; « aucune » saute cette partie
if args.quantile_head == "aucune":
    sys.exit(0)
qh =torch.load(args.quantile_head, weights_only=False)
static = np.load(root / "static.npy").astype(np.float64)
x_st = torch.tensor((static[sidx] - qh["static_mean"]) / qh["static_std"], dtype=torch.float32)
head = QuantileHead(n_spatial_params=static.shape[1], hidden=qh["hidden"], taus=tuple(qh["taus"]))
head.load_state_dict(qh["state_dict"])
scale = np.nanmean(q_obs_all[i_train:i_train_end], axis=0)
scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
with torch.no_grad():
    mu = torch.tensor(q_graph / scale, dtype=torch.float32)
    q_graph_quant = (mu.unsqueeze(-1) + head(x_st, mu)).numpy().astype(np.float64) * scale[None, :, None]
g_taus = [round(float(t), 3) for t in qh["taus"]]
high = q_obs > np.nanquantile(q_obs_all[i_train:i_train_end], 0.9, axis=0)[None, :]
windows = {"printemps (mars-mai)": np.isin(months, [3, 4, 5])[:, None], "ete (juin-sept)": np.isin(months, [6, 7, 8, 9])[:, None], "automne (oct-nov)": np.isin(months, [10, 11])[:, None], "hiver mesure (dec-fev)": np.isin(months, [12, 1, 2])[:, None] & ~recon, "hautes eaux (> q90 entrainement)": high, "toute la periode": np.ones_like(high)}
rows = []
for name, win in windows.items():
    m = win & np.isfinite(q_obs) & common[None, :]
    row = {"regime": name, "jours_stations": int(m.sum())}
    for k, qq, taus in (("graphe", q_graph_quant, g_taus), ("physique", q_phys_quant, phys_taus)):
        lo, hi = qq[..., taus.index(0.05)], qq[..., taus.index(0.95)]
        row[f"{k}_dans_90"] = round(float(((q_obs >= lo) & (q_obs <= hi))[m].mean()), 3)
        row[f"{k}_sous_q05"] = round(float((q_obs < lo)[m].mean()), 3)
        row[f"{k}_sur_q95"] = round(float((q_obs > hi)[m].mean()), 3)
    rows.append(row)
q_tab = pd.DataFrame(rows)
print("Part des observations dans l'intervalle de 0,05 à 0,95 (idéal 0,90), sous le quantile 0,05 et au-dessus du quantile 0,95 (idéal 0,05 chacun), stations communes, jours mesurés")
print(q_tab.to_string(index=False))
q_tab.to_csv(out_dir / "quantiles.csv", index=False)
