"""Parcelles et productions agricoles déclarées (Financière agricole du Québec, BDPPAD) ramenées aux tronçons : part de la superficie du tronçon en cultures annuelles, en foin, et en parcelles déclarées drainées.

Motif (registre R631) : meandre ne connaît qu'une classe « agricole et pâturage ». Les terres cultivées hors foin et pâturage sont pour la plupart drainées ; un drainage agricole ne doit porter que sur elles.

Méthode : chaque parcelle est rattachée à l'unité hydrologique qui contient son centroïde (les parcelles font quelques hectares, les unités quelques kilomètres carrés), sa superficie déclarée (SUPHEC, hectares) est sommée par unité puis par tronçon, et rapportée à l'aire du tronçon tirée des polygones des unités. Le groupe de production FOI est le foin ; tout autre groupe connu est compté en culture annuelle, vergers et petits fruits à part. L'indicateur de drainage (INDPARDRA) n'est renseigné que sur une part des parcelles : les trois états sont gardés.

Usage : python declared_parcels_by_reach.py <fichier .shp de la BDPPAD> <sortie.parquet> [territoires]
"""
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from meandre.adapters.physitel.physitel_loader import _parse_reach
from meandre.utils import paths as _paths

TERRITORIES = ["abit", "cnda", "cndb", "cndc", "cndd", "cnde", "gasp", "labi", "mont", "outm", "outv", "sagu", "slno", "slso"]
PERENNIAL = {"POM", "PTF", "VIV"}
UNKNOWN = {"INC"}


def classify(parcels: pd.DataFrame) -> pd.DataFrame:
    group = parcels["GROPRO"].fillna("INC")
    hay = group == "FOI"
    other = group.isin(PERENNIAL | UNKNOWN)
    parcels["foin_ha"] = np.where(hay, parcels["SUPHEC"], 0.0)
    parcels["annuelles_ha"] = np.where(~hay & ~other, parcels["SUPHEC"], 0.0)
    parcels["autres_ha"] = np.where(other, parcels["SUPHEC"], 0.0)
    parcels["drainee_ha"] = np.where(parcels["INDPARDRA"] == "O", parcels["SUPHEC"], 0.0)
    parcels["non_drainee_ha"] = np.where(parcels["INDPARDRA"] == "N", parcels["SUPHEC"], 0.0)
    parcels["annuelles_drainage_connu_ha"] = np.where(~hay & ~other & parcels["INDPARDRA"].notna(), parcels["SUPHEC"], 0.0)
    parcels["annuelles_drainee_ha"] = np.where(~hay & ~other & (parcels["INDPARDRA"] == "O"), parcels["SUPHEC"], 0.0)
    return parcels


def build_territory(territory: str, parcels: gpd.GeoDataFrame) -> pd.DataFrame:
    t0 = time.time()
    project = Path(_paths.PLATFORMS_ROOT) / "LN24HA" / f"{territory.upper()}_LN24HA_2020" / "physitel"
    units = gpd.read_file(project / "uhrh.shp")
    column = "ident" if "ident" in units.columns else units.columns[0]
    units = units.rename(columns={column: "uhrh"})[["uhrh", "geometry"]]
    units["uhrh"] = units.uhrh.astype(int)
    units["aire_ha"] = units.geometry.area / 1.0e4
    points = parcels.to_crs(units.crs)
    x0, y0, x1, y1 = units.total_bounds
    points = points.cx[x0:x1, y0:y1]
    joined = gpd.sjoin(points, units[["uhrh", "geometry"]], predicate="within", how="inner")
    columns = [c for c in parcels.columns if c.endswith("_ha")]
    by_unit = joined.groupby("uhrh")[columns].sum()
    area = units.set_index("uhrh")["aire_ha"]
    rows = []
    for reach in _parse_reach(project / "troncon.trl"):
        ids = [u for u in reach["uhrh_ids"] if u in area.index]
        if not ids:
            continue
        total = float(area.loc[ids].sum())
        sums = by_unit.reindex(ids).fillna(0.0).sum()
        row = {"region": territory, "troncon": int(reach["id"]), "aire_km2": total / 100.0}
        for c in columns:
            row["part_" + c[:-3]] = float(sums[c]) / total
        rows.append(row)
    d = pd.DataFrame(rows)
    print(f"{territory} : {len(d)} tronçons, {len(joined)} parcelles | part du territoire en cultures annuelles {float((d.part_annuelles * d.aire_km2).sum() / d.aire_km2.sum()):.3f}, en foin {float((d.part_foin * d.aire_km2).sum() / d.aire_km2.sum()):.3f}, déclarée drainée {float((d.part_drainee * d.aire_km2).sum() / d.aire_km2.sum()):.3f} | {time.time() - t0:.0f} s", flush=True)
    return d


def main(source: str, output: str, territories: list[str]) -> None:
    parcels = gpd.read_file(source, columns=["SUPHEC", "GROPRO", "INDPARDRA"], engine="pyogrio")
    parcels = classify(parcels)
    parcels["geometry"] = parcels.geometry.representative_point()
    d = pd.concat([build_territory(t, parcels) for t in territories], ignore_index=True)
    d.to_parquet(output, index=False)
    print(f"-> {output} ({len(d)} tronçons, {d.region.nunique()} territoires)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [t.lower() for t in sys.argv[3:]] or TERRITORIES)
