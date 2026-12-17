"""Cibles des lois de la colonne à nappe, mesurées sur les observations de la province, sans simulation (étape 1 du plan du 2026-12-07).

Jours secs : juin à octobre, apport sous 1 mm la veille, le jour et le lendemain (au bassin pour un débit, au tronçon pour un puits).
1. Rivières : droite log-log de -dQ/dt sur Q par classes de log(Q) (Kirchner 2009), pente b, temps de vidange 1/g aux bas débits (10e centile des jours secs) et aux hauts débits (90e centile), stock qui se vide entre les deux.
2. Puits en nappe libre non influencés : droite de dd/dt sur la profondeur d, pente -1/tau ; amplitude annuelle (écart entre le mois le plus haut et le plus bas, médiane des années).
3. Couples station-puits (puits dans le bassin de la station, plus petit bassin retenu) : droite de ln(Q) sur la profondeur du puits les jours secs, ln Q = c - d/m. Si une seule nappe relie les deux, m est l'échelle de profondeur sur laquelle la transmissivité décroît, et le temps de vidange du débit prédit par le puits vaut m / (dd/dt).
4. Borne haute de l'évapotranspiration : apport moins débit observé, par bassin, sur les années complètes.
Usage : observed_targets.py <entrees-quebec.npz> <longueur-versant-grhq.parquet> <sortie.csv>
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

e = np.load(sys.argv[1], allow_pickle=True)
dates = pd.to_datetime(np.array(e["dates"], dtype="datetime64[D]"))
month = dates.month.to_numpy()
summer = (month >= 6) & (month <= 10)
weights = e["basin_weights"]
coords = e["node_coords"]
apport = e["apport"]
area = (weights > 0).astype(np.float64) @ e["area_km2"]
q = e["q_obs"] * 86.4 / area
p_basin = (weights @ apport.T).T
stations = [str(s) for s in e["station_ids"]]
n_days = len(dates)
t = np.arange(1, n_days - 1)


def dry_days(p):
    return (p[t - 1] < 1) & (p[t] < 1) & (p[t + 1] < 1) & summer[t]


def binned_fit(x, y):
    edges = np.quantile(np.log(x), np.linspace(0, 1, 11))
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (np.log(x) >= lo) & (np.log(x) <= hi)
        if s.sum() >= 3:
            cx.append(np.log(x[s]).mean())
            cy.append(np.log(y[s].mean()))
    return np.polyfit(cx, cy, 1)


rows = []
for k, name in enumerate(stations):
    qq = q[:, k]
    days = t[dry_days(p_basin[:, k])]
    x, y = qq[days], (qq[days - 1] - qq[days + 1]) / 2.0
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 100:
        continue
    b, loga = binned_fit(x[ok], y[ok])
    a = np.exp(loga)
    lo, hi = np.quantile(x[ok], [0.1, 0.9])
    stock = np.log(hi / lo) / a if abs(2 - b) < 1e-6 else (hi ** (2 - b) - lo ** (2 - b)) / (a * (2 - b))
    years = pd.Series(qq, index=dates).groupby(dates.year)
    full = [y for y, s in years if s.notna().sum() >= 360]
    sel = np.isin(dates.year, full)
    excess = (p_basin[sel, k].sum() - np.nansum(qq[sel])) / max(len(full), 1) if full else np.nan
    rows.append({"station": name, "aire_km2": area[k], "b": b, "tau_bas_j": 1 / (a * lo ** (b - 1)), "tau_haut_j": 1 / (a * hi ** (b - 1)), "stock_mm": stock, "q_bas_mm_j": lo, "q_haut_mm_j": hi, "apport_moins_debit_mm_an": excess, "annees_completes": len(full)})
rivers = pd.DataFrame(rows)

wells = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-puits.parquet")
wells = wells[(wells.confinement == "Libre") & (wells.influence != "Oui")]
levels = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-niveaux-journaliers.parquet", columns=["puits", "date", "niveau_m"])
levels["date"] = pd.to_datetime(levels.date)
node_tree = cKDTree(np.c_[coords[:, 0] * np.cos(np.deg2rad(coords[:, 1])), coords[:, 1]])
grhq = pd.read_parquet(sys.argv[2])
grhq_tree = cKDTree(np.c_[grhq.lon * np.cos(np.deg2rad(grhq.lat)), grhq.lat])
wrows, crows = [], []
for _, w in wells.iterrows():
    dist, node = node_tree.query([w.lon * np.cos(np.deg2rad(w.lat)), w.lat])
    if dist * 111.0 > 10.0:
        continue
    d = levels[levels.puits == w.puits].set_index("date").niveau_m.reindex(dates).to_numpy()
    dd = np.full(n_days, np.nan)
    dd[1:-1] = (d[2:] - d[:-2]) / 2.0
    days = t[dry_days(apport[:, node])]
    days = days[np.isfinite(d[days]) & np.isfinite(dd[days])]
    if len(days) < 60:
        continue
    slope = np.polyfit(d[days], dd[days], 1)[0]
    monthly = pd.Series(d, index=dates).groupby([dates.year, dates.month]).mean().unstack()
    monthly = monthly[monthly.notna().sum(axis=1) == 12]
    amplitude = float((monthly.max(axis=1) - monthly.min(axis=1)).median()) if len(monthly) else np.nan
    _, g = grhq_tree.query([w.lon * np.cos(np.deg2rad(w.lat)), w.lat])
    length = float(grhq.longueur_versant_grhq_m.iloc[g])
    tau = -1.0 / slope if slope < 0 else np.inf
    wrows.append({"puits": w.puits, "aquifere": w.aquifere, "jours_secs": len(days), "tau_j": tau, "amplitude_m": amplitude, "baisse_seche_mm_j": float(np.median(dd[days]) * 1000), "longueur_versant_m": length, "diffusivite_m2_j": 4 * length ** 2 / (np.pi ** 2 * tau) if np.isfinite(tau) else np.nan})
    inside = np.where(weights[:, node] > 0)[0]
    if len(inside) == 0:
        continue
    k = inside[np.argmin(area[inside])]
    qq = q[:, k]
    cd = t[dry_days(p_basin[:, k]) & dry_days(apport[:, node])]
    cd = cd[np.isfinite(d[cd]) & np.isfinite(qq[cd]) & (qq[cd] > 0) & np.isfinite(qq[cd - 1]) & np.isfinite(qq[cd + 1]) & (qq[cd - 1] > 0) & (qq[cd + 1] > 0) & np.isfinite(dd[cd])]
    if len(cd) < 60:
        continue
    slope_q, _ = np.polyfit(d[cd], np.log(qq[cd]), 1)
    r = np.corrcoef(d[cd], np.log(qq[cd]))[0, 1]
    rate_q = np.median((np.log(qq[cd - 1]) - np.log(qq[cd + 1])) / 2.0)
    rate_d = np.median(dd[cd])
    m = -1.0 / slope_q if slope_q < 0 else np.inf
    crows.append({"puits": w.puits, "station": stations[k], "aire_km2": area[k], "jours": len(cd), "correlation": r, "m_m": m, "tau_debit_observe_j": 1 / rate_q if rate_q > 0 else np.inf, "tau_debit_predit_par_puits_j": m / rate_d if rate_d > 0 and np.isfinite(m) else np.inf})
wells_t, couples = pd.DataFrame(wrows), pd.DataFrame(crows)


def quartiles(s):
    s = s[np.isfinite(s)]
    return f"{s.median():.3g} ({s.quantile(0.25):.3g} à {s.quantile(0.75):.3g}, n = {len(s)})"


print(f"RIVIERES, {len(rivers)} stations, jours secs de juin à octobre, {dates[0].year}-{dates[-1].year}")
for c, label in (("b", "pente b de la loi de vidange"), ("tau_bas_j", "temps de vidange aux bas débits (jours)"), ("tau_haut_j", "temps de vidange aux hauts débits de récession (jours)"), ("stock_mm", "stock qui se vide entre les deux (mm)"), ("q_bas_mm_j", "bas débit (mm/j)"), ("q_haut_mm_j", "haut débit de récession (mm/j)"), ("apport_moins_debit_mm_an", "apport moins débit (mm/an), borne haute de l'ETR")):
    print(f"  {label} : {quartiles(rivers[c])}")
print(f"  corrélation de rang du temps de vidange aux bas débits avec l'aire du bassin : {rivers[['tau_bas_j', 'aire_km2']].corr(method='spearman').iloc[0, 1]:.2f}")
print(f"PUITS en nappe libre non influencés, {len(wells_t)} exploitables, {int(np.isfinite(wells_t.tau_j).sum())} qui baissent vers une base")
for c, label in (("tau_j", "temps de vidange (jours)"), ("amplitude_m", "amplitude annuelle (m)"), ("baisse_seche_mm_j", "baisse par jour sec (mm/j)"), ("longueur_versant_m", "longueur de versant (m)"), ("diffusivite_m2_j", "diffusivité (m²/j)")):
    print(f"  {label} : {quartiles(wells_t[c])}")
for aq, g in wells_t.groupby("aquifere"):
    print(f"  {aq} : temps de vidange {quartiles(g.tau_j)}, amplitude {quartiles(g.amplitude_m)}")
print(f"COUPLES station-puits : {len(couples)}, dont {int((couples.correlation < 0).sum())} où le débit baisse quand la nappe descend")
good = couples[couples.correlation < -0.3]
print(f"  couples à corrélation sous -0,3 : {len(good)}")
for c, label in (("correlation", "corrélation de ln(Q) avec la profondeur"), ("m_m", "échelle de profondeur m (m)"), ("tau_debit_observe_j", "temps de vidange observé du débit ces jours-là (jours)"), ("tau_debit_predit_par_puits_j", "temps de vidange du débit prédit par le puits (jours)")):
    print(f"  {label} : tous {quartiles(couples[c])} | corrélés {quartiles(good[c])}")
out = sys.argv[3]
rivers.to_csv(out.replace(".csv", "-rivieres.csv"), index=False)
wells_t.to_csv(out.replace(".csv", "-puits.csv"), index=False)
couples.to_csv(out.replace(".csv", "-couples.csv"), index=False)
