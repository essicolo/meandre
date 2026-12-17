"""Temps de vidange de la nappe lu sur les puits en nappe libre non influencés, sans simulation.

Jours secs de juin à octobre : apport sous 1 mm au tronçon du puits la veille, le jour et le lendemain. Sur ces jours, la profondeur d de la nappe suit dd/dt = (d0 - d) / tau, avec d0 la profondeur de la base de drainage, inconnue. La droite de dd/dt sur d, jours de baisse et de hausse confondus, a la pente -1/tau. Un puits a besoin d'au moins 60 jours secs. La diffusivité de l'aquifère T/Sy se déduit du premier mode de la récession de Boussinesq linéarisée entre une rivière et une ligne de partage à la distance L : tau = 4 L² Sy / (pi² T), donc T/Sy = 4 L² / (pi² tau), avec L la longueur de versant du GRHQ au tronçon du puits. Elle fixe la réponse d'un cours d'eau à un pompage à la distance a (Glover et Balmer 1954) : la part du pompage prise à la rivière vaut erfc(a / (2 sqrt(D t))), la moitié au bout de t50 = a² / (4 D 0,2275).
Usage : well_recession.py <entrees.npz> <territoire> <longueur-versant-grhq.parquet>
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

e = np.load(sys.argv[1], allow_pickle=True)
region = sys.argv[2]
dates = pd.to_datetime(np.array(e["dates"], dtype="datetime64[D]"))
apport = e["apport"]
coords = e["node_coords"]
w = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-puits.parquet")
w = w[(w.region == region) & (w.confinement == "Libre") & (w.influence != "Oui")]
lv = pd.read_parquet("D:/meandre-data/derives/auxiliaires/rsesq-niveaux-journaliers.parquet", columns=["puits", "date", "niveau_m"])
grhq = pd.read_parquet(sys.argv[3])
grhq = grhq[grhq.territoire == region]
tree = cKDTree(grhq[["lon", "lat"]].to_numpy())
rows = []
for _, well in w.iterrows():
    s = lv[lv.puits == well.puits].set_index(pd.to_datetime(lv[lv.puits == well.puits].date)).niveau_m
    s = s.reindex(dates)
    p = pd.Series(apport[:, int(well.node_idx)], index=dates)
    dry = (p.shift(1) < 1) & (p < 1) & (p.shift(-1) < 1) & dates.month.isin([6, 7, 8, 9, 10])
    dd = (s.shift(-1) - s.shift(1)) / 2.0
    ok = dry & s.notna() & dd.notna()
    if ok.sum() < 60:
        continue
    slope, _ = np.polyfit(s[ok].to_numpy(), dd[ok].to_numpy(), 1)
    if slope >= 0:
        rows.append((well.puits, well.aquifere, int(ok.sum()), np.inf, np.nan, np.nan))
        continue
    tau = -1.0 / slope
    _, i = tree.query([well.lon, well.lat])
    length = float(grhq.longueur_versant_grhq_m.iloc[i])
    rows.append((well.puits, well.aquifere, int(ok.sum()), tau, length, 4.0 * length ** 2 / (np.pi ** 2 * tau)))
t = pd.DataFrame(rows, columns=["puits", "aquifere", "jours_secs", "tau_jours", "longueur_m", "diffusivite_m2_j"])
print(t.round(1).to_string(index=False))
f = t[np.isfinite(t.tau_jours)]
print(f"{len(t)} puits de {region} exploitables, {len(f)} à pente négative")
q = f[["tau_jours", "longueur_m", "diffusivite_m2_j"]].quantile([0.25, 0.5, 0.75])
print(q.round(1).to_string())
d = float(f.diffusivite_m2_j.median())
for a in (100, 300, 1000):
    print(f"pompage à {a} m de la rivière, diffusivité médiane : moitié du pompage prise à la rivière après {a ** 2 / (4 * d * 0.2275):.0f} jours")
