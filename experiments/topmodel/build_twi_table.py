"""Table de l'indice topographique d'humidité par tronçon, lue par `column.twi_table`.

Source : indice d'humidité topographique (TWI = ln(aire spécifique / tan pente)) du ministère des Forêts, calculé sur le modèle numérique de terrain LiDAR, agrégé par tronçon le 2026-09-17 (`humidite-lidar-troncons.parquet` : moyenne, quantiles 10, 50 et 90 %, couverture). La loi d'aire saturée de TOPMODEL ne lit que la dispersion de l'indice dans le tronçon : avec une distribution normale, la part saturée vaut 1 − Φ(D / (m σ)), D le déficit de stockage et m la décroissance de la transmissivité. σ est tiré des quantiles 10 et 90 % (σ = (q90 − q10) / 2,563). Un tronçon couvert à moins de 80 % par le LiDAR reste sans valeur ; la colonne lui donne la médiane de la table.

Usage : python experiments/topmodel/build_twi_table.py <humidite-lidar-troncons.parquet> <reach-quebec.npz> <sortie.parquet>
"""
import sys

import numpy as np
import polars as pl

ORDER = ["abit", "cnda", "cndb", "cndc", "cndd", "cnde", "gasp", "labi", "mont", "outm", "outv", "sagu", "slno", "slso"]
twi = pl.read_parquet(sys.argv[1])
twi = pl.concat([twi.filter(pl.col("region") == r).sort("troncon") for r in ORDER])
coords = np.load(sys.argv[2], allow_pickle=True)["coords"].astype(np.float64)
assert twi.height == coords.shape[0], (twi.height, coords.shape)
covered = (twi["couv_twi_q10"].fill_null(0.0).to_numpy() >= 0.8) & (twi["couv_twi_q90"].fill_null(0.0).to_numpy() >= 0.8)
sd = (twi["twi_q90"].to_numpy().astype(float) - twi["twi_q10"].to_numpy().astype(float)) / 2.563
sd = np.where(covered & np.isfinite(sd) & (sd > 0), sd, np.nan)
out = pl.DataFrame({"lon": coords[:, 0], "lat": coords[:, 1], "twi_sd": sd})
out.write_parquet(sys.argv[3])
print(f"{int(np.isfinite(sd).sum())} tronçons sur {len(sd)} avec un écart-type d'indice ; médiane {np.nanmedian(sd):.2f}, 10e et 90e centiles {np.nanpercentile(sd, 10):.2f} et {np.nanpercentile(sd, 90):.2f}")
