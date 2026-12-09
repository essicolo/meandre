"""Crue, étiage et hiver séparément, modèle de graphe contre GRU témoin, sur les stations jamais vues des deux modèles.

Grandeurs par station sur la période de validation, rapport simulé sur observé aux mêmes jours mesurés : KGE ; crue = débit maximal annuel moyen et écart en jours de la date du maximum annuel ; étiage = minimum annuel du débit moyen sur 7 jours de juin à septembre ; hiver = débit moyen de décembre à février sur les seuls jours mesurés (les jours reconstitués sous glace de `stations.npz` sont écartés) ; volume = débit moyen. Médiane des stations, et part des stations où le graphe est plus près de l'observé (rapport en logarithme absolu, écart de date en valeur absolue, KGE plus haut).

Usage : regime_report.py config series.npz fold_csv --witness-dir DIR [--data-root R]
`series.npz` est une sortie `series-eNN.npz` de train_graph.py ; `fold_csv` le fichier de validation du même entraînement (colonne `ecartee`).
"""
import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("series")
ap.add_argument("fold_csv")
ap.add_argument("--witness-dir", required=True)
ap.add_argument("--data-root", default="")
args = ap.parse_args()
cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
root = Path(args.data_root or cfg["data"]["root"])
p = cfg["period"]
st = np.load(root / "stations.npz", allow_pickle=True)
all_dates = pd.DatetimeIndex(np.load(root / "dates.npy"))
ids = [str(s) for s in st["station_ids"]]
z = np.load(args.series, allow_pickle=True)
d = pd.DatetimeIndex(z["dates"])
assert [str(s) for s in z["station_ids"]] == ids
win = (d >= p["val_start"]) & (d <= p["val_end"])
days = d[win]
q_obs = z["q_obs"][win].astype(np.float64)
q_g = z["q_sim"][win].astype(np.float64)
recon = st["reconstructed"][all_dates.searchsorted(days[0]):all_dates.searchsorted(days[-1]) + 1]
q_w = np.full_like(q_obs, np.nan)
witness_held = np.zeros(len(ids), bool)
for f in sorted(Path(args.witness_dir).glob("gru256-pli*.npz")):
    w = np.load(f, allow_pickle=True)
    wd = pd.DatetimeIndex(w["dates"])
    j = wd.searchsorted(days[0])
    assert wd[j] == days[0] and wd[j + days.size - 1] == days[-1]
    pos = {str(s): k for k, s in enumerate(w["station_ids"])}
    for s, sid in enumerate(ids):
        k = pos.get(sid)
        if k is not None and w["held_out"][k]:
            q_w[:, s] = w["q_sim"][j:j + days.size, k]
            witness_held[s] = True
held = pd.read_csv(args.fold_csv, index_col=0)["ecartee"].astype(bool).reindex(ids).to_numpy() & witness_held
months, years = days.month.to_numpy(), days.year.to_numpy()


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (s.std() / o.std() - 1.0) ** 2 + (s.mean() / o.mean() - 1.0) ** 2)


def metrics(o, s, rec):
    ok = np.isfinite(o) & np.isfinite(s)
    if ok.sum() < 300:
        return None
    out = {"kge": kge(o[ok], s[ok]), "volume": s[ok].mean() / o[ok].mean()}
    peaks, lags, lows = [], [], []
    for y in np.unique(years):
        m = (years == y) & ok
        if m.sum() < 300:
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


rows = []
for s, sid in enumerate(ids):
    if not held[s]:
        continue
    a, b = metrics(q_obs[:, s], q_g[:, s], recon[:, s]), metrics(q_obs[:, s], q_w[:, s], recon[:, s])
    if a is None or b is None:
        continue
    rows += [{"station": sid, "modele": "graphe", **a}, {"station": sid, "modele": "gru", **b}]
t = pd.DataFrame(rows)
g, w = t[t.modele == "graphe"].set_index("station"), t[t.modele == "gru"].set_index("station")
lines = []
for col in ["kge", "volume", "crue_max_annuel", "crue_ecart_date_j", "etiage_q7min_ete", "hiver_mesure"]:
    both = g[col].notna() & w[col].notna()
    a, b = g.loc[both, col], w.loc[both, col]
    if col == "kge":
        better = a > b
    elif col == "crue_ecart_date_j":
        better = a.abs() < b.abs()
    else:
        better = np.abs(np.log(np.clip(a, 1e-6, None))) < np.abs(np.log(np.clip(b, 1e-6, None)))
    lines.append({"grandeur": col, "stations": int(both.sum()), "graphe_mediane": round(float(a.median()), 3), "gru_mediane": round(float(b.median()), 3), "part_graphe_plus_pres": round(float(better.mean()), 2)})
print(f"{p['val_start']} à {p['val_end']}, stations jamais vues des deux modèles ; rapports simulé sur observé (1 = juste), écart de date en jours (positif = simulé en retard)")
print(pd.DataFrame(lines).to_string(index=False))
t.to_csv(Path(args.series).with_name(Path(args.series).stem.replace("series", "regimes") + ".csv"), index=False)

# Volume par mois, simulé sur observé aux mêmes jours mesurés, médiane des mêmes stations, sur toute la série enregistrée (la saisonnalité demande plus que trois ans)
full_obs, full_g = z["q_obs"].astype(np.float64), z["q_sim"].astype(np.float64)
full_m = d.month.to_numpy()
sel = [ids.index(s_) for s_ in g.index]
month_rows = []
for k in range(1, 13):
    m = full_m == k
    ok = np.isfinite(full_obs[m][:, sel]) & np.isfinite(full_g[m][:, sel])
    r = np.where(ok, full_g[m][:, sel], 0.0).sum(0) / np.maximum(np.where(ok, full_obs[m][:, sel], 0.0).sum(0), 1e-9)
    month_rows.append({"mois": k, "volume_graphe_sur_observe": round(float(np.median(r[ok.sum(0) > 30])), 2)})
print(f"Volume par mois, graphe, {str(d[0])[:10]} à {str(d[-1])[:10]}, médiane des {len(sel)} stations ci-dessus")
print(pd.DataFrame(month_rows).to_string(index=False))
