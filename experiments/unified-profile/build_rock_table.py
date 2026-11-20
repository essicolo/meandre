"""Conductivité et porosité de drainage du roc par tronçon, tirées de la lithologie du SIGEOM.

Pour chaque tronçon, les parts de surface des huit classes de lithologie (`sigeom-geologie-socle-troncons.parquet`,
registre R115) pondèrent les propriétés publiées de `docs/rock-properties.toml` : moyenne géométrique pour la
conductivité, moyenne arithmétique pour la porosité de drainage. Un tronçon sans lithologie classée prend la médiane.
Les coordonnées viennent de la table `nodes` de chaque base de territoire ; la colonne les relit par (lon, lat).

    python experiments/unified-profile/build_rock_table.py <dossier des bases DuckDB> <table SIGEOM> <sortie parquet>
"""
import sys
import tomllib
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
bases, sigeom_path, output = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
properties = tomllib.loads((Path(__file__).resolve().parents[2] / "docs" / "rock-properties.toml").read_text(encoding="utf-8"))
classes = list(properties)
sigeom = pl.read_parquet(sigeom_path).select("region", "troncon", *[f"litho_{c}" for c in classes])
shares = sigeom.select([pl.col(f"litho_{c}").fill_null(0.0) for c in classes]).to_numpy()
total = shares.sum(axis=1)
log_k = np.log10([properties[c]["k_m_per_s"] * 86400.0 for c in classes])
porosity = np.array([properties[c]["drainable_porosity"] for c in classes])
classified = total > 0.5
k_rock = np.where(classified, 10 ** ((shares * log_k).sum(axis=1) / np.maximum(total, 1e-9)), np.nan)
sy_rock = np.where(classified, (shares * porosity).sum(axis=1) / np.maximum(total, 1e-9), np.nan)
sigeom = sigeom.select("region", "troncon").with_columns(k_rock_m_per_day=pl.Series(k_rock), drainable_porosity=pl.Series(sy_rock))
nodes = []
for region in sigeom["region"].unique().sort().to_list():
    base = bases / f"{region}.duckdb"
    if not base.exists():
        continue
    con = duckdb.connect(str(base), read_only=True)
    nodes.append(pl.from_arrow(con.execute("SELECT node_id AS troncon, lon, lat FROM nodes").arrow()).with_columns(region=pl.lit(region)))
    con.close()
table = pl.concat(nodes).join(sigeom, on=["region", "troncon"], how="left")
median_k = float(np.nanmedian(table["k_rock_m_per_day"].to_numpy()))
median_sy = float(np.nanmedian(table["drainable_porosity"].to_numpy()))
missing = table["k_rock_m_per_day"].is_null() | table["k_rock_m_per_day"].is_nan()
table = table.with_columns(
    k_rock_m_per_day=pl.when(missing).then(median_k).otherwise(pl.col("k_rock_m_per_day")),
    drainable_porosity=pl.when(missing).then(median_sy).otherwise(pl.col("drainable_porosity")),
    lithology_classified=~missing,
)
table.write_parquet(output)
print(f"{table.height} tronçons, {int(missing.sum())} sans lithologie classée (médiane : {median_k:.3g} m/j, {median_sy:.3f})")
print(table.select(pl.col("k_rock_m_per_day").quantile(0.05).alias("K 5e"), pl.col("k_rock_m_per_day").median().alias("K médiane"), pl.col("k_rock_m_per_day").quantile(0.95).alias("K 95e"), pl.col("drainable_porosity").quantile(0.05).alias("porosité 5e"), pl.col("drainable_porosity").quantile(0.95).alias("porosité 95e")))
