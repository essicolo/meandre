"""Compare aux cibles de l'étape 1 les mêmes signatures calculées sur des séries simulées déjà enregistrées. Usage : simulated_laws.py <bassins.npz> <series.npz> ..."""
import sys
import numpy as np, pandas as pd
D = np.load(sys.argv[1], allow_pickle=True)
ids = [str(s) for s in D["station_ids"]]
dates = pd.DatetimeIndex(D["dates"])
month = dates.month.to_numpy()
summer = (month >= 6) & (month <= 10)
P = D["apport"]
to = D["area_km2"] * 1000 / 86400
n = len(dates)
t = np.arange(1, n - 1)
riv = pd.read_csv("cibles-rivieres.csv").set_index("station")
wells = pd.read_csv("cibles-puits.csv")
couples = pd.read_csv("cibles-couples.csv")
def dry(p):
    return (p[t - 1] < 1) & (p[t] < 1) & (p[t + 1] < 1) & summer[t]
def binned_fit(x, y):
    edges = np.quantile(np.log(x), np.linspace(0, 1, 11)); cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (np.log(x) >= lo) & (np.log(x) <= hi)
        if s.sum() >= 3:
            cx.append(np.log(x[s]).mean()); cy.append(np.log(y[s].mean()))
    return np.polyfit(cx, cy, 1)
def q3(s):
    s = np.asarray(s, float); s = s[np.isfinite(s)]
    return f"{np.median(s):.3g} ({np.quantile(s, .25):.3g} à {np.quantile(s, .75):.3g}, n = {len(s)})"
print("CIBLES OBSERVÉES")
print("  rivières : pente b", q3(riv.b), "| vidange bas débits (j)", q3(riv.tau_bas_j), "| hauts débits (j)", q3(riv.tau_haut_j), "| stock (mm)", q3(riv.stock_mm))
print("  puits libres : vidange (j)", q3(wells.tau_j), "| amplitude annuelle (m)", q3(wells.amplitude_m), "| baisse par jour sec (mm/j)", q3(wells.baisse_seche_mm_j))
good = couples[couples.correlation < -0.3]
print("  couples puits-station corrélés : échelle m de ln Q sur la profondeur (m)", q3(good.m_m))
for f in sys.argv[2:]:
    z = np.load(f, allow_pickle=True)
    assert len(z["dates"]) == n
    rows, wrows = [], []
    for k, name in enumerate(ids):
        qq = z["q_sim"][:, k] / to[k]
        qo = z["q_obs"][:, k]
        days = t[dry(P[:, k])]
        days = days[np.isfinite(qo[days])]  # mêmes jours que l'observé
        x, y = qq[days], (qq[days - 1] - qq[days + 1]) / 2.0
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() >= 100 and name in riv.index:
            b, loga = binned_fit(x[ok], y[ok]); a = np.exp(loga)
            lo, hi = np.quantile(x[ok], [0.1, 0.9])
            rows.append(dict(station=name, b=b, tau_bas_j=1 / (a * lo ** (b - 1)), tau_haut_j=1 / (a * hi ** (b - 1)), q_bas=lo, part_jours_en_baisse=ok.mean()))
        for pos, lab in ((0, "bas"), (1, "haut")):
            d = z["water_table_depth"][:, k, pos].astype(float)
            dd = np.full(n, np.nan); dd[1:-1] = (d[2:] - d[:-2]) / 2.0
            dy = t[dry(P[:, k])]
            slope = np.polyfit(d[dy], dd[dy], 1)[0]
            monthly = pd.Series(d, index=dates).groupby([dates.year, dates.month]).mean().unstack()
            amp = float((monthly.max(axis=1) - monthly.min(axis=1)).median())
            lq = np.log(np.clip(qq[dy], 1e-9, None))
            okq = qq[dy] > 1e-6
            m = -1.0 / np.polyfit(d[dy][okq], lq[okq], 1)[0] if okq.sum() > 60 and np.ptp(d[dy][okq]) > 1e-6 else np.nan
            wrows.append(dict(station=name, position=lab, tau_j=-1.0 / slope if slope < 0 else np.inf, amplitude_m=amp, baisse_seche_mm_j=float(np.median(dd[dy]) * 1000), profondeur_m=float(np.median(d)), m_m=m))
    r = pd.DataFrame(rows).set_index("station"); w = pd.DataFrame(wrows)
    j = r.join(riv, rsuffix="_obs")
    print("\n" + f)
    print("  rivières simulées (", len(r), "stations) : pente b", q3(r.b), "| vidange bas débits (j)", q3(r.tau_bas_j), "| hauts débits (j)", q3(r.tau_haut_j))
    print("    rapport simulé/observé du temps de vidange aux bas débits", q3(j.tau_bas_j / j.tau_bas_j_obs), "| aux hauts débits", q3(j.tau_haut_j / j.tau_haut_j_obs), "| corrélation de rang bas débits", round(j[["tau_bas_j", "tau_bas_j_obs"]].corr(method="spearman").iloc[0, 1], 2))
    for lab in ("bas", "haut"):
        g = w[w.position == lab]
        print(f"  nappe simulée, {lab} de versant : profondeur médiane (m)", q3(g.profondeur_m), "| vidange (j)", q3(g.tau_j), "| amplitude annuelle (m)", q3(g.amplitude_m), "| baisse par jour sec (mm/j)", q3(g.baisse_seche_mm_j), "| échelle m (m)", q3(g.m_m[g.m_m > 0]))
