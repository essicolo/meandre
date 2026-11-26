"""Part de l'aire de chaque tronçon dont l'écoulement traverse un plan d'eau hors réseau avant d'atteindre le réseau, depuis l'altitude, l'occupation du sol, les lacs et les rivières de PHYSITEL (100 m).

Le réseau est fait des rivières et des lacs routés (lacs.shp, chacun son tronçon). L'eau libre hors réseau est la classe « eau » (code 2) de l'occupation du sol hors des rivières et des lacs routés. Chaque cellule suit la direction d'écoulement D8 jusqu'à la première cellule d'eau libre hors réseau ou du réseau ; elle est « drainée par un lac » si c'est de l'eau libre hors réseau. La table donne, par tronçon, cette part de l'aire et la part d'eau libre hors réseau, à comparer à la part du modèle 1 − exp(−c f) (lacs hors réseau).

    python experiments/topographic-index/build_lake_drained_fraction.py <dossier de sortie> MONT [SLSO ...]
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import rasterio
from pysheds.grid import Grid
from rasterio import features

from meandre.adapters.physitel.hydrotel_calib import _parse_reach

np.in1d = np.isin
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)
STEP = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}


def build(territory: str, platforms: str) -> pl.DataFrame:
    d = Path(platforms) / "LN24HA" / f"{territory.upper()}_LN24HA_2020" / "physitel"
    grid = Grid.from_raster(str(d / "altitude.tif"))
    dem = grid.read_raster(str(d / "altitude.tif"))
    fdir = np.asarray(grid.flowdir(grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem))), dirmap=DIRMAP))
    with rasterio.open(d / "uhrh.tif") as src:
        uhrh = src.read(1)
        transform, shape = src.transform, src.shape
    burn = lambda name: features.rasterize(((g, 1) for g in gpd.read_file(d / name).geometry if g is not None and not g.is_empty), out_shape=shape, transform=transform, all_touched=True, dtype="uint8").astype(bool) if (d / name).exists() else np.zeros(shape, bool)
    network = burn("lacs.shp") | burn("rivieres.shp")
    with rasterio.open(d / "occupation_sol.tif") as src:
        occupation = src.read(1)
    lake, river = (occupation == 2) & ~network, network
    # Étiquette de chaque cellule : 1 si son chemin rencontre un lac d'abord, 0 une rivière, −1 inconnu ; mémoïsée le long des chemins.
    label = np.full(shape, -1, dtype=np.int8)
    label[lake] = 1
    label[river] = 0
    rows, cols = shape
    for i0 in range(rows):
        for j0 in range(cols):
            if label[i0, j0] >= 0 or uhrh[i0, j0] <= 0:
                continue
            path = []
            i, j = i0, j0
            result = 0
            while True:
                if label[i, j] >= 0:
                    result = label[i, j]
                    break
                path.append((i, j))
                step = STEP.get(int(fdir[i, j]))
                if step is None or len(path) > 20000:
                    break
                i, j = i + step[0], j + step[1]
                if not (0 <= i < rows and 0 <= j < cols):
                    break
            for (a, b) in path:
                label[a, b] = result
    reach_of = {}
    for t in _parse_reach(d / "troncon.trl"):
        for u in t["uhrh_ids"]:
            reach_of[abs(int(u))] = int(t["id"])
    ok = uhrh > 0
    reach = np.vectorize(lambda u: reach_of.get(abs(int(u)), 0), otypes=[np.int64])(uhrh[ok])
    lab = label[ok]
    df = pl.DataFrame({"node_id": reach, "lake": (lab == 1).astype(np.float64), "lakecell": lake[ok].astype(np.float64)}).filter(pl.col("node_id") > 0)
    out = df.group_by("node_id").agg(pl.col("lake").mean().alias("lake_drained_fraction"), pl.col("lakecell").mean().alias("lake_area_fraction"), pl.len().alias("n_cells")).with_columns(pl.lit(territory.lower()).alias("territory"))
    print(f"{territory} : {out.height} tronçons ; part de l'aire drainée par un lac, médiane {out['lake_drained_fraction'].median():.3f}, moyenne {out['lake_drained_fraction'].mean():.3f} ; part en lac, moyenne {out['lake_area_fraction'].mean():.3f}", flush=True)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir, territories = Path(sys.argv[1]), sys.argv[2:]
    for t in territories:
        build(t, "C:/Users/parse01/documents-locaux/GitHub/plateformes-hydrotel").write_parquet(out_dir / f"lacs-{t.lower()}.parquet")
