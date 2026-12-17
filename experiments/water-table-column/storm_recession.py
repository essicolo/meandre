"""Par où passe l'eau d'orage d'été : la décrue qui suit une pointe d'orage suit-elle la courbe de vidange des jours secs, celle du stock du débit de base, ou descend-elle plus vite ?

Sur les débits observés seuls, juin à octobre. Pour chaque station, la courbe de vidange de temps sec est ajustée sur les jours éloignés de toute pluie (aucun apport de 2 mm ou plus dans les 6 jours précédents, ni le jour même, ni le lendemain) : log(-dQ/dt) = a + b log Q (Brutsaert et Nieber 1977), dérivée centrée. Après chaque pointe d'orage (apport d'au moins 10 mm après 3 jours sous 2 mm, pointe dans les 4 jours), chaque jour de décrue sans pluie est comparé à cette courbe au même débit : rapport r = (-dQ/dt observé) / (-dQ/dt de temps sec). r proche de 1 : l'eau d'orage sort du même stock que le débit de base ; r nettement au-dessus de 1 : un chemin plus rapide. Comparaison seulement dans la plage de débits couverte par les jours secs de la station, sans extrapolation.

Usage : storm_recession.py <bassins-quebec.npz> [sortie.csv]
"""
import sys

import numpy as np
import pandas as pd

DRY_RAIN_MM = 2.0
DRY_DAYS = 6
STORM_MM = 10.0
MAX_LAG = 6


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    dates = pd.DatetimeIndex(z["dates"])
    month = dates.month.to_numpy()
    summer = (month >= 6) & (month <= 10)
    rows, fits = [], []
    for j, sid in enumerate(z["station_ids"]):
        sid = str(sid)
        area = float(z["area_km2"][j])
        q = z["q_obs"][:, j].astype(float) * 86.4 / area  # mm/j
        p = z["apport"][:, j].astype(float)
        n = len(q)
        wet = p >= DRY_RAIN_MM
        recent = np.convolve(wet.astype(float), np.ones(DRY_DAYS + 1), mode="full")[:n]  # pluie dans les 6 jours précédents ou le jour même
        dq = np.full(n, np.nan)
        dq[1:-1] = (q[:-2] - q[2:]) / 2.0
        nxt = np.r_[wet[1:], True]
        dry = summer & (recent == 0) & ~nxt & np.isfinite(dq) & (dq > 0) & (q > 0)
        if dry.sum() < 30:
            continue
        x, y = np.log(q[dry]), np.log(dq[dry])
        b, a = np.polyfit(x, y, 1)
        qmin, qmax = np.quantile(q[dry], [0.02, 0.98])
        fits.append((sid, area, int(dry.sum()), b, qmin, qmax))
        for t0 in range(3, n - MAX_LAG - 6):
            if not summer[t0] or p[t0] < STORM_MM or p[t0 - 3:t0].max() >= DRY_RAIN_MM:
                continue
            seg = q[t0:t0 + 5]
            if not np.isfinite(seg).all():
                continue
            pk = t0 + int(np.argmax(seg))
            for lag in range(1, MAX_LAG + 1):
                t = pk + lag
                if p[pk + 1:t + 2].max() >= DRY_RAIN_MM:
                    break
                if not (np.isfinite(dq[t]) and dq[t] > 0 and qmin <= q[t] <= qmax):
                    continue
                pred = np.exp(a + b * np.log(q[t]))
                rows.append((sid, area, t0, lag, q[t], q[pk], p[t0:pk + 1].sum(), dq[t] / pred))
    fits = pd.DataFrame(fits, columns=["station", "aire_km2", "jours_secs", "b", "q_min", "q_max"])
    df = pd.DataFrame(rows, columns=["station", "aire_km2", "debut", "jours_apres_pointe", "q", "q_pointe", "pluie_mm", "rapport"])
    print(f"{len(fits)} stations à courbe de temps sec (exposant b médian {fits.b.median():.2f}, quartiles {fits.b.quantile(0.25):.2f} et {fits.b.quantile(0.75):.2f}) ; {df.debut.nunique()} débuts d'orage, {len(df)} jours de décrue comparables", flush=True)
    df["territoire"] = df.station.str.split(":").str[0]
    df["log_r"] = np.log(df.rapport)
    per = df.groupby(["station", "jours_apres_pointe"]).log_r.median().unstack()
    print("rapport médian (médiane des stations de la médiane par station), par jour après la pointe :")
    print("  " + " | ".join(f"jour {k} : {np.exp(per[k].median()):.2f} ({per[k].notna().sum()} st.)" for k in per.columns))
    df["classe_aire"] = pd.cut(df.aire_km2, [0, 100, 1000, 1e6], labels=["<100 km²", "100-1000 km²", ">1000 km²"])
    for name, g in [("classe d'aire", "classe_aire"), ("territoire", "territoire")]:
        print(f"par {name}, jours 1-2 puis 3-6 après la pointe (rapport médian des stations, nombre de stations) :")
        for k, sub in df.groupby(g, observed=True):
            e = sub[sub.jours_apres_pointe <= 2].groupby("station").log_r.median()
            l = sub[sub.jours_apres_pointe >= 3].groupby("station").log_r.median()
            print(f"  {k} : {np.exp(e.median()):.2f} ({len(e)}) puis {np.exp(l.median()):.2f} ({len(l)})")
    df["classe_pluie"] = pd.cut(df.pluie_mm, [0, 20, 35, 55, 1e6], labels=["10-20", "20-35", "35-55", "55+"])
    print("par classe de pluie, jours 1-2 après la pointe :")
    for k, sub in df[df.jours_apres_pointe <= 2].groupby("classe_pluie", observed=True):
        s = sub.groupby("station").log_r.median()
        print(f"  {k} mm : {np.exp(s.median()):.2f} ({len(s)} st., {len(sub)} jours) ; part des jours à r > 2 : {(sub.rapport > 2).mean():.2f}")
    if len(sys.argv) > 2:
        df.to_csv(sys.argv[2], index=False)
        fits.to_csv(sys.argv[2].replace(".csv", "-courbes.csv"), index=False)


if __name__ == "__main__":
    main()
