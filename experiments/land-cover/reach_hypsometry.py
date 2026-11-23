"""Hypsométrie par tronçon : altitude moyenne de tranches de surface égale, tirée du relief de PHYSITEL (altitude.tif, 100 m) et de la carte des unités hydrologiques (uhrh.tif).

Motif (registre R635) : le manteau simulé d'un tronçon passe de 75 % à 10 % de son maximum plus vite que celui de la grille NEISIM, quel que soit le réglage de la fonte ; un tronçon est traité comme un point, à une seule altitude. Les tranches donnent au module de neige l'étalement du relief sans aucun paramètre appris.

Sortie parquet : region, troncon, cellules, altitude_m (moyenne), ecart_type_m, puis dz_1 à dz_K, écart en mètres de l'altitude moyenne de chaque tranche à celle du tronçon, de la plus basse à la plus haute.

Usage : python reach_hypsometry.py <sortie.parquet> [nombre de tranches] [territoires]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from meandre.adapters.physitel.physitel_loader import _parse_reach
from meandre.utils import paths as _paths

TERRITORIES = ["abit", "cnda", "cndb", "cndc", "cndd", "cnde", "gasp", "labi", "mont", "outm", "outv", "sagu", "slno", "slso"]


def build_territory(territory: str, bands: int) -> pd.DataFrame:
    t0 = time.time()
    project = Path(_paths.PLATFORMS_ROOT) / "LN24HA" / f"{territory.upper()}_LN24HA_2020" / "physitel"
    with rasterio.open(project / "uhrh.tif") as r:
        unit = r.read(1)
    with rasterio.open(project / "altitude.tif") as r:
        altitude = r.read(1).astype(np.float64)
        nodata = r.nodata
    if unit.shape != altitude.shape:
        raise ValueError(f"{territory} : grilles de tailles différentes, {unit.shape} et {altitude.shape}")
    reaches = _parse_reach(project / "troncon.trl")
    reach_of_unit = np.zeros(int(unit.max()) + 1, dtype=np.int64)
    for reach in reaches:
        for u in reach["uhrh_ids"]:
            if 0 < int(u) < len(reach_of_unit):
                reach_of_unit[int(u)] = int(reach["id"])
    unit = unit.astype(np.int64)
    valid = (unit > 0) & np.isfinite(altitude) & (altitude != nodata)
    reach = reach_of_unit[unit[valid]]
    z = altitude[valid][reach > 0]
    reach = reach[reach > 0]
    order = np.lexsort((z, reach))
    reach, z = reach[order], z[order]
    ids, start, count = np.unique(reach, return_index=True, return_counts=True)
    rank = np.arange(len(reach)) - np.repeat(start, count)
    band = np.minimum((rank * bands) // np.repeat(count, count), bands - 1)
    slot = np.repeat(np.arange(len(ids)), count)
    total = np.bincount(slot * bands + band, weights=z, minlength=len(ids) * bands).reshape(len(ids), bands)
    cells = np.bincount(slot * bands + band, minlength=len(ids) * bands).reshape(len(ids), bands)
    band_mean = total / np.maximum(cells, 1)
    mean = np.bincount(slot, weights=z) / count
    deviation = np.sqrt(np.maximum(np.bincount(slot, weights=z * z) / count - mean ** 2, 0.0))
    band_mean = np.where(cells > 0, band_mean, mean[:, None])
    d = pd.DataFrame({"region": territory, "troncon": ids, "cellules": count, "altitude_m": mean, "ecart_type_m": deviation})
    for k in range(bands):
        d[f"dz_{k + 1}"] = band_mean[:, k] - mean
    print(f"{territory} : {len(d)} tronçons sur {len(reaches)} | écart-type de l'altitude dans le tronçon, médiane {np.median(deviation):.0f} m, 90e centile {np.percentile(deviation, 90):.0f} m | tranche haute moins tranche basse, médiane {np.median(band_mean[:, -1] - band_mean[:, 0]):.0f} m | {time.time() - t0:.0f} s", flush=True)
    return d


if __name__ == "__main__":
    output = sys.argv[1]
    bands = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    d = pd.concat([build_territory(t, bands) for t in ([t.lower() for t in sys.argv[3:]] or TERRITORIES)], ignore_index=True)
    d.to_parquet(output, index=False)
    print(f"-> {output} ({len(d)} tronçons, {bands} tranches) | étendue médiane {np.median(d[f'dz_{bands}'] - d['dz_1']):.0f} m, 10e et 90e centiles {np.percentile(d[f'dz_{bands}'] - d['dz_1'], 10):.0f} et {np.percentile(d[f'dz_{bands}'] - d['dz_1'], 90):.0f} m")
