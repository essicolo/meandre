"""Longueur de versant par tronçon (groundwater.hillslope_length_table), version du 2026-12-01, corrigée sur la table du 2026-11-19.

La table du 19 novembre (`.data/densite_drainage_1119.py`) donne L_GRHQ = 1 / (2 Dd), Dd la densité de drainage du réseau hydrographique détaillé (GRHQ) dans un disque de l'aire locale du tronçon, et L_PHYSITEL = A_local / (2 l), l la longueur du tronçon de PHYSITEL. Trois défauts, constatés à l'audit du 1er décembre : 114 valeurs infinies et 28 non finies (aucun cours d'eau du GRHQ dans le disque), 741 tronçons où L_GRHQ dépasse L_PHYSITEL (152 au-delà de 10 km, jusqu'à 152 km), et 3 431 tronçons absents (les lacs, et les tronçons sans territoire au moment du calcul), qui prenaient au lancement la médiane de la table.

Règles, toutes tirées des données :
- `grhq` : L_GRHQ fini, positif et au plus L_PHYSITEL, gardé tel quel.
- `physitel_bound` : L_GRHQ fini mais supérieur à L_PHYSITEL, ramené à L_PHYSITEL. Le GRHQ contient les rivières de PHYSITEL, sa densité de drainage ne peut pas être plus faible ; le dépassement vient d'un disque de mesure sans cours d'eau du GRHQ (lacs, bordure de la couverture).
- `neighbours` : L_GRHQ non fini, ou tronçon lac, ou tronçon absent : médiane des `--neighbours` tronçons de rivière du même territoire les plus proches ayant une valeur `grhq`. Pour un tronçon de rivière, la valeur est ensuite bornée par L_PHYSITEL comme ci-dessus. Un lac n'a pas de L_PHYSITEL (l'aire locale d'un lac n'est pas drainée le long de son tronçon de sortie, A_local / 2 l y vaut 19 km en médiane) et garde la médiane des voisins.

La colonne lue par le modèle reste `longueur_versant_grhq_m` ; `longueur_versant_grhq_brut_m` garde la valeur du 19 novembre.

    python experiments/topographic-index/build_hillslope_length_table.py <longueur-versant-grhq.parquet> <dossier des bases DuckDB> <sortie.parquet> [--neighbours 5]
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from scipy.spatial import cKDTree


def key(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns((pl.col("lon").cast(pl.Float64).round(4) * 1e6 + pl.col("lat").cast(pl.Float64).round(4)).alias("k"))


def correct(nodes: pl.DataFrame, k: int) -> pl.DataFrame:
    """nodes : un territoire, colonnes lon, lat, is_lake, physitel_m (A_local / 2 l, nulle pour un lac), grhq_raw_m (nulle si absent).
    Rend les colonnes longueur_versant_grhq_m et source selon les règles du module."""
    g = nodes["grhq_raw_m"].fill_null(np.nan).to_numpy().astype(np.float64)
    p = nodes["physitel_m"].fill_null(np.nan).to_numpy().astype(np.float64)
    lake = nodes["is_lake"].to_numpy()
    river_p = ~lake & np.isfinite(p) & (p > 0)
    valid = ~lake & np.isfinite(g) & (g > 0) & (~river_p | (g <= p))
    bound = ~lake & np.isfinite(g) & (g > 0) & river_p & (g > p)
    out = np.where(valid, g, np.nan)
    out = np.where(bound, p, out)
    source = np.where(valid, "grhq", np.where(bound, "physitel_bound", "neighbours"))
    rest = source == "neighbours"
    if rest.any():
        if valid.sum() < k:
            raise ValueError(f"{int(valid.sum())} tronçons à longueur du GRHQ valide, moins que les {k} voisins demandés")
        lat = nodes["lat"].to_numpy().astype(np.float64)
        lon = nodes["lon"].to_numpy().astype(np.float64)
        c = np.cos(np.deg2rad(lat[valid].mean()))
        xy = np.column_stack([lon * c, lat])
        _, idx = cKDTree(xy[valid]).query(xy[rest], k=k)
        fill = np.median(g[valid][np.atleast_2d(idx).reshape(int(rest.sum()), k)], axis=1)
        fill = np.where(river_p[rest], np.minimum(fill, p[rest]), fill)
        out[rest] = fill
    if not np.all(np.isfinite(out) & (out > 0)):
        raise ValueError("longueur de versant non finie ou nulle après correction")
    return nodes.with_columns(pl.Series("longueur_versant_grhq_m", out), pl.Series("source", source))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    neighbours = 5
    if "--neighbours" in args:
        i = args.index("--neighbours")
        neighbours = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    old_path, base_dir, out_path = args[0], Path(args[1]), args[2]
    old = key(pl.read_parquet(old_path)).select("k", "densite_km_km2", pl.col("longueur_versant_grhq_m").alias("grhq_raw_m"))
    parts = []
    for base in sorted(base_dir.glob("*.duckdb")):
        t = base.stem
        c = duckdb.connect(str(base), read_only=True)
        if "territorial" not in [r[0] for r in c.sql("show tables").fetchall()]:
            continue
        n = pl.from_arrow(c.sql("select n.node_id, n.lon, n.lat, n.is_lake, t.area_km2_local, e.edge_attr_0 as reach_length_m from nodes n join territorial t using(node_idx) left join edges e on e.src = n.node_idx").arrow())
        n = key(n).join(old, on="k", how="left").with_columns(pl.when(~pl.col("is_lake") & (pl.col("reach_length_m") > 0)).then(pl.col("area_km2_local") * 1e6 / (2.0 * pl.col("reach_length_m"))).otherwise(None).alias("physitel_m"))
        n = correct(n, neighbours)
        counts = dict(n.group_by("source").len().iter_rows())
        L = n["longueur_versant_grhq_m"].to_numpy()
        print(f"{t} : {n.height} tronçons ; grhq {counts.get('grhq', 0)}, bornés par PHYSITEL {counts.get('physitel_bound', 0)}, voisins {counts.get('neighbours', 0)} ; médiane {np.median(L):.0f} m, 99e centile {np.quantile(L, 0.99):.0f} m, maximum {L.max():.0f} m", flush=True)
        parts.append(n.select(pl.lit(t).alias("territoire"), "node_id", "lon", "lat", "is_lake", "source", "densite_km_km2", "longueur_versant_grhq_m", pl.col("grhq_raw_m").alias("longueur_versant_grhq_brut_m"), pl.col("physitel_m").alias("longueur_versant_physitel_m")))
    out = pl.concat(parts)
    out.write_parquet(out_path)
    L = out["longueur_versant_grhq_m"].to_numpy()
    print(f"province : {out.height} tronçons, médiane {np.median(L):.0f} m, centiles 10 / 90 / 99 {np.quantile(L, 0.1):.0f} / {np.quantile(L, 0.9):.0f} / {np.quantile(L, 0.99):.0f} m, au-delà de 10 km {(L > 1e4).sum()} -> {out_path}")
