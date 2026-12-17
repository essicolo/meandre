"""Stock lent exigé par les récessions d'été, observé et simulé (Kirchner 2009), sans simulation.

Jours de récession : mai à octobre, apport du bassin sous 1 mm la veille, le jour et le lendemain, débit observé en baisse. Par station, en mm/j rapportés à la surface du bassin : droite log-log de -dQ/dt sur Q par classes de log(Q), -dQ/dt = a Q^b. La sensibilité g(Q) = a Q^(b-1) donne le temps de vidange 1/g aux bas débits (10e centile des jours de récession), qui est aussi le temps de réponse du débit à un prélèvement constant pris dans ce stock. Le stock dynamique entre le 10e et le 90e centile vaut l'intégrale de dQ / g(Q). Le simulé est lu aux jours de récession de l'observé.
Usage : recession_storage.py <entrees.npz> <debut> <fin> <nom>=<q.npz> ...
"""
import sys

import numpy as np

e = np.load(sys.argv[1], allow_pickle=True)
start, end = np.datetime64(sys.argv[2]), np.datetime64(sys.argv[3])
area = (e["basin_weights"] > 0).astype(float) @ e["area_km2"]
dates_in = np.array(e["dates"], dtype="datetime64[D]")
apport = e["basin_weights"] @ e["apport"].T


def series(path):
    z = np.load(path, allow_pickle=True)
    d = np.array(z["dates"], dtype="datetime64[D]")
    sel = (d >= start) & (d <= end)
    assert [str(s).split(":")[-1] for s in z["station_ids"]] == [str(s) for s in e["station_ids"]]
    return d[sel], z["q_obs"][sel] * 86.4 / area, z["q_sim"][sel] * 86.4 / area


def fit(q, days):
    x, y = q[days], (q[days - 1] - q[days + 1]) / 2.0
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 40:
        return None
    edges = np.quantile(np.log(x), np.linspace(0, 1, 11))
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (np.log(x) >= lo) & (np.log(x) <= hi)
        if s.sum() >= 3:
            cx.append(np.log(x[s]).mean())
            cy.append(np.log(y[s].mean()))
    b, loga = np.polyfit(cx, cy, 1)
    return b, np.exp(loga)


def storage(b, a, q_lo, q_hi):
    if abs(2.0 - b) < 1e-6:
        return np.log(q_hi / q_lo) / a
    return (q_hi ** (2.0 - b) - q_lo ** (2.0 - b)) / (a * (2.0 - b))


rows = {}
for arg in sys.argv[4:]:
    name, path = arg.split("=")
    d, obs, sim = series(path)
    idx = np.searchsorted(dates_in, d)
    assert (dates_in[idx] == d).all()
    p = apport[:, idx].T
    m = d.astype("datetime64[M]").astype(int) % 12 + 1
    t = np.arange(1, len(d) - 1)
    for k in range(obs.shape[1]):
        dry = (p[t - 1, k] < 1) & (p[t, k] < 1) & (p[t + 1, k] < 1) & (m[t] >= 5) & (m[t] <= 10)
        falling = np.isfinite(obs[t - 1, k]) & np.isfinite(obs[t + 1, k]) & (obs[t + 1, k] < obs[t - 1, k])
        days = t[dry & falling]
        fo, fs = fit(obs[:, k], days), fit(sim[:, k], days)
        if fo is None or fs is None:
            continue
        q_lo, q_hi = np.nanquantile(obs[days, k], [0.1, 0.9])
        r = rows.setdefault(e["station_ids"][k], {})
        for tag, (b, a) in (("observe", fo), (name, fs)):
            r[tag] = (b, 1.0 / (a * q_lo ** (b - 1.0)), storage(b, a, q_lo, q_hi), q_lo, q_hi)
names = ["observe"] + [a.split("=")[0] for a in sys.argv[4:]]
common = [s for s, r in rows.items() if all(n in r for n in names)]
print(f"{len(common)} stations communes, jours de récession mai-octobre, {sys.argv[2]} à {sys.argv[3]}")
q_lo = np.median([rows[s]["observe"][3] for s in common])
q_hi = np.median([rows[s]["observe"][4] for s in common])
print(f"débit des jours de récession, médiane des stations : 10e centile {q_lo:.2f} mm/j, 90e centile {q_hi:.2f} mm/j")
print("modèle | pente b | temps de vidange aux bas débits (jours) | stock dynamique entre les deux centiles (mm)")
for n in names:
    v = np.array([rows[s][n][:3] for s in common])
    q = np.quantile(v, [0.25, 0.5, 0.75], axis=0)
    print(f"{n} | {q[1, 0]:.2f} ({q[0, 0]:.2f} à {q[2, 0]:.2f}) | {q[1, 1]:.0f} ({q[0, 1]:.0f} à {q[2, 1]:.0f}) | {q[1, 2]:.0f} ({q[0, 2]:.0f} à {q[2, 2]:.0f})")
