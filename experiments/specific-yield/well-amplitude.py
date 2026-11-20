"""Amplitude saisonnière mesurée de la nappe aux puits libres, contre la porosité de drainage que donnent les dépôts.

Pour une nappe libre, la remontée saisonnière vaut la recharge divisée par la porosité de drainage : à recharge
comparable, l'amplitude du niveau doit décroître quand la porosité de drainage croît. Lit les puits libres et non
influencés du réseau de suivi, calcule par puits la médiane sur les années de l'écart entre le niveau mensuel le
plus haut et le plus bas, et la compare au type d'aquifère du puits et à la porosité de drainage du tronçon
apparié, moyenne des matériaux de la carte écoforestière pondérée par leur surface.

Usage : python well-amplitude.py <dossier des tables auxiliaires> <porosites.toml>
"""
import sys
import tomllib

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
aux, toml_path = sys.argv[1:3]
with open(toml_path, "rb") as f:
    sy_class = tomllib.load(f)["specific_yield"]
wells = pl.read_parquet(f"{aux}/rsesq-puits.parquet").filter((pl.col("confinement") == "Libre") & (pl.col("influence") != "Oui"))
levels = pl.read_parquet(f"{aux}/rsesq-niveaux-journaliers.parquet", columns=["puits", "date", "niveau_m"]).with_columns(pl.col("date").cast(pl.Date))
monthly = levels.group_by("puits", pl.col("date").dt.year().alias("year"), pl.col("date").dt.month().alias("month")).agg(pl.col("niveau_m").mean())
yearly = monthly.group_by("puits", "year").agg(n=pl.len(), amplitude=pl.col("niveau_m").max() - pl.col("niveau_m").min()).filter(pl.col("n") >= 10)
amplitude = yearly.group_by("puits").agg(years=pl.len(), amplitude_m=pl.col("amplitude").median()).filter(pl.col("years") >= 3)
materials = pl.read_parquet(f"{aux}/materiaux-ecoforestier-troncons.parquet")
names = [k for k in sy_class if k in materials.columns]
materials = materials.with_columns(sy_deposits=sum(pl.col(k) * sy_class[k] for k in names) / pl.col("couverture")).filter(pl.col("couverture") > 0.5)
d = wells.join(amplitude, on="puits").join(materials.select("region", "troncon", "sy_deposits", "couverture"), on=["region", "troncon"], how="left")
print(f"puits libres non influencés avec au moins trois années complètes : {d.height}")
for kind in ("Roc", "Mort-terrain"):
    s = d.filter(pl.col("aquifere") == kind)
    print(f"aquifère {kind} : {s.height} puits, amplitude annuelle médiane {s['amplitude_m'].median():.2f} m (quartiles {s['amplitude_m'].quantile(0.25):.2f} à {s['amplitude_m'].quantile(0.75):.2f}), distance médiane au tronçon {s['distance_km'].median():.1f} km")
c = d.filter(pl.col("sy_deposits").is_not_null())
print(f"puits dont le tronçon est couvert à plus de 50 % par la carte des matériaux : {c.height}")
for kind in ("tous", "Roc", "Mort-terrain"):
    s = c if kind == "tous" else c.filter(pl.col("aquifere") == kind)
    if s.height >= 8:
        x, y = np.log(s["sy_deposits"].to_numpy()), np.log(s["amplitude_m"].to_numpy())
        slope = np.polyfit(x, y, 1)[0]
        rng = np.random.default_rng(0)
        boot = [np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
        print(f"{kind} ({s.height} puits) : corrélation des logarithmes amplitude et porosité des dépôts {np.corrcoef(x, y)[0, 1]:+.2f} (intervalle à 90 % {np.quantile(boot, 0.05):+.2f} à {np.quantile(boot, 0.95):+.2f}), pente {slope:+.2f} (attendue −1), porosité des dépôts de {np.exp(x.min()):.3f} à {np.exp(x.max()):.3f}")
