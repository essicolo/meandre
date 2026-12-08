"""Hauteur au-dessus du cours d'eau (HAND) et distance au cours d'eau le long de l'écoulement, feuillet par feuillet, résumées en histogrammes croisés par unité hydrologique (UHRH) de PHYSITEL.

Pour chaque feuillet : le modèle numérique de terrain LiDAR du ministère (1 m, lu à distance à la résolution demandée par ses aperçus) est assemblé avec une marge prise sur les feuillets voisins, pour que les chemins d'écoulement qui traversent la limite du feuillet restent justes ; chaîne whitebox (brèche des dépressions au moindre coût, pointeur D8, accumulation, cours d'eau au-delà de chaque aire seuil, hauteur et distance) ; la grille de 100 m des UHRH du territoire est projetée sur le feuillet au plus proche voisin ; seules les cellules du feuillet lui-même, hors marge, sont comptées. Sortie par feuillet : un tableau (seuil, uhrh, classe de hauteur, classe de distance, nombre de cellules, cellules de cours d'eau), reprise possible (un feuillet déjà fait est sauté).

Usage : hand_sheets.py <territoire> <liste-feuillets.csv> <sortie> --factor 2 --thresholds-ha 3,10,25 --workers 6
"""
import argparse
import os
import shutil
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE = "https://diffusion.mffp.gouv.qc.ca/Diffusion/DonneeGratuite/Foret/IMAGERIE/Produits_derives_LiDAR"
GDAL_ENV = dict(GDAL_HTTP_USERAGENT="Mozilla/5.0", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="8", GDAL_HTTP_RETRY_DELAY="5", CPL_VSIL_CURL_CACHE_SIZE="200000000")
NODATA = -9999.0
HAND_EDGES = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, np.inf])
DIST_EDGES = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, np.inf])


def sheet_index(crs):
    import geopandas as gpd
    idx = gpd.read_file("zip://D:/meandre-data/sources/humidite-lidar/index-feuillets-shp.zip!URL_twi.shp" if os.name == "nt" else os.environ["MEANDRE_INDEX_FEUILLETS"])
    return idx.to_crs(crs)


def read_mosaic(sheet, neighbours, factor, margin_m, out_path):
    """Feuillet et marge prise sur ses voisins, à la résolution du facteur ; rend le chemin du raster et la fenêtre du feuillet (lignes, colonnes)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import from_bounds
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(f"/vsicurl/{BASE}/{sheet[:3]}/{sheet}/MNT_{sheet}.tif") as r:
            crs = r.crs
            res = r.res[0] * factor
            left, bottom, right, top = r.bounds
        L, B, R, T = left - margin_m, bottom - margin_m, right + margin_m, top + margin_m
        width, height = int(round((R - L) / res)), int(round((T - B) / res))
        transform = rasterio.transform.from_origin(L, T, res, res)
        mosaic = np.full((height, width), NODATA, dtype="float32")
        for s in [sheet] + neighbours:
            try:
                with rasterio.open(f"/vsicurl/{BASE}/{s[:3]}/{s}/MNT_{s}.tif") as src:
                    r = src if src.crs == crs else WarpedVRT(src, crs=crs, resampling=Resampling.bilinear)  # voisin d'un autre fuseau, reprojeté
                    l2, b2, r2, t2 = max(L, r.bounds.left), max(B, r.bounds.bottom), min(R, r.bounds.right), min(T, r.bounds.top)
                    if l2 >= r2 or b2 >= t2:
                        continue
                    win = from_bounds(l2, b2, r2, t2, r.transform)
                    rows, cols = int(round((t2 - b2) / res)), int(round((r2 - l2) / res))
                    a = r.read(1, window=win, out_shape=(rows, cols), resampling=Resampling.average, masked=True, boundless=False)
                    r0, c0 = int(round((T - t2) / res)), int(round((l2 - L) / res))
                    data = a.filled(NODATA)
                    good = (data > -100) & np.isfinite(data)
                    sub = mosaic[r0:r0 + rows, c0:c0 + cols]
                    sub[good[:sub.shape[0], :sub.shape[1]]] = data[:sub.shape[0], :sub.shape[1]][good[:sub.shape[0], :sub.shape[1]]]
            except Exception as e:
                print(f"{sheet} : voisin {s} illisible ({e})", flush=True)
        prof = dict(driver="GTiff", height=height, width=width, count=1, dtype="float32", crs=crs, transform=transform, nodata=NODATA, compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
        with rasterio.open(out_path, "w", **prof) as w:
            w.write(mosaic, 1)
    core = (int(round(margin_m / res)), int(round(margin_m / res)), int(round((top - bottom) / res)), int(round((right - left) / res)))
    return crs, transform, res, core


def process(sheet, neighbours, territory_grid, factor, thresholds, margin_m, breach_m, out_dir):
    import rasterio
    import whitebox
    from rasterio.warp import reproject, Resampling
    target = Path(out_dir) / f"{sheet}.npz"
    if target.exists():
        return sheet, "déjà fait", 0.0
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix=f"hand-{sheet}-"))
    try:
        dem = work / "mnt.tif"
        crs, transform, res, (r0, c0, nr, nc) = read_mosaic(sheet, neighbours, factor, margin_m, dem)
        t_read = time.time() - t0
        wbt = whitebox.WhiteboxTools()
        wbt.set_verbose_mode(False)
        wbt.set_working_dir(str(work))
        wbt.breach_depressions_least_cost("mnt.tif", "breche.tif", dist=int(breach_m / res), fill=True)
        wbt.d8_flow_accumulation("breche.tif", "acc.tif", out_type="cells")
        # UHRH de la grille de 100 m projetées sur le feuillet
        g = np.load(territory_grid, allow_pickle=True)
        ids_src = g["ids"].astype("int32")
        uhrh = np.zeros((nr, nc), dtype="int32")
        core_transform = transform * transform.translation(c0, r0)
        reproject(ids_src, uhrh, src_transform=rasterio.transform.Affine.from_gdal(*g["transform"]), src_crs=str(g["crs"]), dst_transform=core_transform, dst_crs=crs, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
        with rasterio.open(work / "breche.tif") as r:
            valid = (r.read(1)[r0:r0 + nr, c0:c0 + nc] != NODATA)
        keep = valid & (uhrh > 0)
        rows = []
        for th in thresholds:
            cells = max(1, int(round(th * 1e4 / (res * res))))
            wbt.extract_streams("acc.tif", "riv.tif", threshold=cells, zero_background=True)
            wbt.elevation_above_stream("breche.tif", "riv.tif", "hand.tif")
            wbt.downslope_distance_to_stream("breche.tif", "riv.tif", "dist.tif")
            with rasterio.open(work / "riv.tif") as r:
                stream = r.read(1)[r0:r0 + nr, c0:c0 + nc] > 0
            with rasterio.open(work / "hand.tif") as r:
                h = r.read(1)[r0:r0 + nr, c0:c0 + nc]
            with rasterio.open(work / "dist.tif") as r:
                d = r.read(1)[r0:r0 + nr, c0:c0 + nc]
            ok = keep & np.isfinite(h) & np.isfinite(d) & (h > -1e3) & (d > -1e3)
            hb = np.clip(np.searchsorted(HAND_EDGES, np.maximum(h[ok], 0.0), side="right") - 1, 0, len(HAND_EDGES) - 2)
            db = np.clip(np.searchsorted(DIST_EDGES, np.maximum(d[ok], 0.0), side="right") - 1, 0, len(DIST_EDGES) - 2)
            u = uhrh[ok]
            key = (u.astype(np.int64) * len(HAND_EDGES) + hb) * len(DIST_EDGES) + db
            uk, inv = np.unique(key, return_inverse=True)
            count = np.bincount(inv)
            streams = np.bincount(inv, weights=stream[ok].astype(np.float64)).astype(np.int64)
            hsum = np.bincount(inv, weights=np.maximum(h[ok], 0.0).astype(np.float64))
            rows.append(np.stack([np.full(len(uk), th), uk // (len(HAND_EDGES) * len(DIST_EDGES)), (uk // len(DIST_EDGES)) % len(HAND_EDGES), uk % len(DIST_EDGES), count, streams, hsum], 1))
        table = np.concatenate(rows) if rows else np.zeros((0, 7))
        np.savez_compressed(target, table=table, columns=np.array(["seuil_ha", "uhrh", "classe_hand", "classe_distance", "cellules", "cellules_riviere", "somme_hand"]), hand_edges=HAND_EDGES, dist_edges=DIST_EDGES, res_m=res, read_s=t_read, total_s=time.time() - t0)
        return sheet, f"lecture {t_read:.0f} s", time.time() - t0
    except Exception:
        return sheet, "ÉCHEC " + traceback.format_exc()[-600:], time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("territory")
    ap.add_argument("sheets_csv")
    ap.add_argument("out")
    ap.add_argument("--grid", default="")
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--thresholds-ha", default="3,10,25")
    ap.add_argument("--margin-m", type=float, default=1500.0)  # longueur de versant au 99e centile 674 m, au maximum 3 771 m
    ap.add_argument("--breach-m", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--part", default="")  # i/n : ne traiter qu'une part de la liste, pour répartir entre machines
    args = ap.parse_args()
    import pandas as pd
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = args.grid or f"D:/meandre-data/derives/reconstruction/grille-{args.territory}.npz"
    g = np.load(grid, allow_pickle=True)
    idx = sheet_index(str(g["crs"]))
    sheets = sorted(pd.read_csv(args.sheets_csv).iloc[:, 0].astype(str).tolist())
    if args.part:
        i, n = (int(x) for x in args.part.split("/"))
        sheets = sheets[i::n]
    geom = dict(zip(idx.feuillet, idx.geometry))
    jobs = {}
    for s in sheets:
        poly = geom[s]
        nb = [f for f in idx.feuillet[idx.intersects(poly.buffer(10.0))] if f != s]
        jobs[s] = nb
    thresholds = [float(x) for x in args.thresholds_ha.split(",")]
    print(f"{len(sheets)} feuillets, {args.workers} en parallèle, résolution {args.factor} m, seuils {thresholds} ha", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, s, jobs[s], grid, args.factor, thresholds, args.margin_m, args.breach_m, str(out)) for s in sheets]
        for f in as_completed(futs):
            s, msg, dt = f.result()
            done += 1
            print(f"{done}/{len(sheets)} {s} : {msg}, {dt:.0f} s (écoulé {(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
