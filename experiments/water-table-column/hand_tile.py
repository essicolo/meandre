"""Hauteur au-dessus du cours d'eau le plus proche (HAND, Nobre et al. 2011) et distance au cours d'eau le long de l'écoulement, sur un feuillet du modèle numérique de terrain LiDAR du ministère (1 m, aperçus à 2, 4, 8 et 16 m), pour l'essai de résolution et de seuil de réseau.

Le feuillet est lu à distance à la résolution demandée, avec une marge prise sur les feuillets voisins si elle est demandée. Chaîne whitebox : brèche des dépressions au moindre coût (ponts et ponceaux absents du modèle), remplissage du reste, pointeur D8, accumulation, cours d'eau au-delà d'une aire seuil, hauteur au-dessus du cours d'eau et distance au cours d'eau. Le résumé imprime, pour chaque seuil, la densité de drainage et la distribution du bas de la hauteur, là où une nappe peut affleurer.

Usage : hand_tile.py <feuillet> <sortie> --factor 4 --thresholds-ha 1,2,5,10
"""
import argparse
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

BASE = "https://diffusion.mffp.gouv.qc.ca/Diffusion/DonneeGratuite/Foret/IMAGERIE/Produits_derives_LiDAR"
GDAL_ENV = dict(GDAL_HTTP_USERAGENT="Mozilla/5.0", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3")
NODATA = -9999.0


def read_dem(sheet: str, factor: int, out: Path) -> Path:
    url = f"/vsicurl/{BASE}/{sheet[:3]}/{sheet}/MNT_{sheet}.tif"
    with rasterio.Env(**GDAL_ENV), rasterio.open(url) as r:
        shape = (r.height // factor, r.width // factor)
        a = r.read(1, out_shape=shape, resampling=Resampling.average, masked=True)
        transform = r.transform * r.transform.scale(r.width / shape[1], r.height / shape[0])
        prof = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="float32", crs=r.crs, transform=transform, nodata=NODATA, compress="deflate", tiled=True)
    data = a.filled(NODATA).astype("float32")
    data[(data < -100) | ~np.isfinite(data)] = NODATA
    path = out / f"mnt-{sheet}-{factor}m.tif"
    with rasterio.open(path, "w", **prof) as w:
        w.write(data, 1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("out")
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--thresholds-ha", default="1,2,5,10")
    ap.add_argument("--breach-dist-m", type=float, default=100.0)  # longueur maximale d'une brèche (remblai de route sur un ponceau)
    args = ap.parse_args()
    import whitebox
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wbt = whitebox.WhiteboxTools()
    wbt.set_verbose_mode(False)
    wbt.set_working_dir(str(out.resolve()))
    t0 = time.time()
    dem = read_dem(args.sheet, args.factor, out)
    res = float(args.factor)
    tag = f"{args.sheet}-{args.factor}m"
    print(f"{tag} : lecture {time.time() - t0:.0f} s", flush=True)
    t = time.time()
    breached = f"breche-{tag}.tif"
    wbt.breach_depressions_least_cost(dem.name, breached, dist=int(args.breach_dist_m / res), fill=True)
    pointer, accum = f"d8-{tag}.tif", f"acc-{tag}.tif"
    wbt.d8_pointer(breached, pointer)
    wbt.d8_flow_accumulation(breached, accum, out_type="cells")
    print(f"{tag} : brèches, pointeur, accumulation {time.time() - t:.0f} s", flush=True)
    with rasterio.open(out / breached) as r:
        z = r.read(1, masked=True)
    valid = ~z.mask
    area_km2 = valid.sum() * res * res / 1e6
    for th in [float(x) for x in args.thresholds_ha.split(",")]:
        t = time.time()
        cells = max(1, int(round(th * 1e4 / (res * res))))
        streams, hand, dist = f"riv-{tag}-{th:g}ha.tif", f"hand-{tag}-{th:g}ha.tif", f"dist-{tag}-{th:g}ha.tif"
        wbt.extract_streams(accum, streams, threshold=cells, zero_background=True)
        wbt.elevation_above_stream(breached, streams, hand)
        wbt.downslope_distance_to_stream(breached, streams, dist)
        with rasterio.open(out / streams) as r:
            s = r.read(1) > 0
        with rasterio.open(out / hand) as r:
            h = r.read(1, masked=True)
        with rasterio.open(out / dist) as r:
            d = r.read(1, masked=True)
        ok = valid & ~h.mask & ~d.mask & (h.data > -1e3)
        hv, dv = h.data[ok], d.data[ok]
        length_km = s[valid].sum() * res / 1000.0  # approximation : une cellule de cours d'eau vaut une longueur de cellule
        dd = length_km / area_km2
        frac = {f"<{b:g}": float((hv < b).mean()) for b in (0.1, 0.25, 0.5, 1.0, 2.0)}
        q = np.percentile(hv, [5, 25, 50, 75, 95])
        print(f"{tag} seuil {th:g} ha : densité {dd:.2f} km/km² (versant 1/(2D) {1000 / (2 * dd):.0f} m), distance médiane {np.median(dv):.0f} m, HAND quantiles 5-25-50-75-95 {np.round(q, 2).tolist()} m, part " + ", ".join(f"{k} m {v:.3f}" for k, v in frac.items()) + f" ({time.time() - t:.0f} s)", flush=True)
    print(f"{tag} : total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
