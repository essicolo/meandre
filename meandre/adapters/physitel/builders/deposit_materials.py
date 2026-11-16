"""Matériau sous le sol par tronçon, tiré de la carte écoforestière originale provinciale.

Sert au plafond de percolation par la physique (2026-11-16) : sous la couche 3, l'eau traverse le
dépôt meuble puis, s'il est mince, le roc ; la conductivité de ce matériau limite la percolation.
Ce module ne donne que les parts de chaque matériau par tronçon, pas de conductivité.

Le code `dep_sur` se lit d'après le dictionnaire du ministère (feuille DEPOT_DE_SURFACE) :
premier chiffre, la famille génétique ; lettre suivante, le faciès ; suffixe Y, épaisseur de 50 cm
à 1 m ; suffixe M, de 25 à 50 cm ; préfixes R et M, dépôt mince avec affleurements fréquents ; R seul,
le roc. Un dépôt d'un mètre ou moins est compté « mince sur roc » : sous la couche 3, c'est le roc
qui reçoit l'eau. Les polygones sans dépôt (eau, terres agricoles et urbaines hors inventaire)
restent non cartographiés ; le tronçon porte sa part couverte et rien n'est comblé.

    python -m meandre.adapters.physitel.builders.deposit_materials abit cnda ...
"""
import os
import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd

from meandre.adapters.physitel.physitel_loader import _parse_reach
from meandre.utils import paths as _paths

GPKG = os.environ.get("ECOFORESTIER_PROVINCIAL", "C:/Users/parse01/donnees-meandre/sources-extraites/ecoforestier/CARTE_ECO_ORI_PROV.gpkg")
OUTPUT = f"{_paths.DERIVED_ROOT}/auxiliaires/materiaux-ecoforestier-troncons.parquet"
RESOLUTION = 100.0
PLATE = "LN24HA"

# Matériau par préfixe de code (famille et faciès), du plus précis au plus général.
MATERIALS = {
    "1AA": "till_argileux",
    "1BP": "moraine_grossiere", "1BF": "moraine_grossiere", "1BG": "moraine_grossiere", "1BC": "moraine_grossiere", "1BI": "moraine_grossiere",
    "1": "till",
    "2": "fluvioglaciaire",
    "3": "fluviatile",
    "4GA": "argile", "4": "sable",
    "5A": "argile", "5G": "argile", "5": "sable",
    "6": "sable",
    "7": "organique",
    "8": "alteration",
    "9": "sable",
}
NAMES = ("till", "till_argileux", "moraine_grossiere", "fluvioglaciaire", "fluviatile", "sable", "argile", "organique", "alteration", "roc")


def classify(code) -> tuple[str | None, bool]:
    """Matériau et drapeau « mince sur roc » d'un code dep_sur ; (None, False) si le code est vide."""
    if not isinstance(code, str) or not code.strip():
        return None, False
    c = code.strip().upper()
    if c == "R" or c.startswith("RC") or c.startswith("RS"):
        return "roc", True
    thin = False
    if c[0] in "RM" and len(c) > 1 and c[1].isdigit():
        c, thin = c[1:], True
    if c.endswith(("Y", "M")):
        thin = True
    for k in sorted(MATERIALS, key=len, reverse=True):
        if c.startswith(k):
            return MATERIALS[k], thin
    return None, thin


def build_territory(reg: str) -> pd.DataFrame:
    import geopandas as gpd
    import pyogrio
    from rasterio import features
    from rasterio.transform import from_origin
    t0 = time.time()
    proj = f"{_paths.PLATFORMS_ROOT}/{PLATE}/{reg.upper()}_{PLATE}_2020"
    uh = gpd.read_file(f"{proj}/physitel/uhrh.shp")
    col = "ident" if "ident" in uh.columns else uh.columns[0]
    uh = uh.rename(columns={col: "uhrh"})[["uhrh", "geometry"]]
    uh["uhrh"] = uh.uhrh.astype(int)
    crs = uh.crs
    x0, y0, x1, y1 = uh.total_bounds
    shape_value = (int(np.ceil((y1 - y0) / RESOLUTION)), int(np.ceil((x1 - x0) / RESOLUTION)))
    transform = from_origin(x0, y1, RESOLUTION, RESOLUTION)
    ids = features.rasterize(((g, int(u)) for g, u in zip(uh.geometry, uh.uhrh)), out_shape=shape_value, transform=transform, fill=0, dtype=np.int32)
    bbox = tuple(uh.to_crs(32198).total_bounds + np.array([-5e3, -5e3, 5e3, 5e3]))
    pee = pyogrio.read_dataframe(GPKG, layer="pee_ori_prov", columns=["dep_sur"], bbox=bbox).to_crs(crs)
    cls = [classify(c) for c in pee.dep_sur]
    codes = {n: i + 1 for i, n in enumerate(NAMES)}
    pee["materiau"] = [codes.get(m, 0) for m, _ in cls]
    pee["mince"] = [int(t) for _, t in cls]
    unknown = pee.dep_sur[[m is None and isinstance(c, str) and c.strip() != "" for (m, _), c in zip(cls, pee.dep_sur)]]
    mat = features.rasterize(((g, int(v)) for g, v in zip(pee.geometry, pee.materiau) if v > 0), out_shape=shape_value, transform=transform, fill=0, dtype=np.int16)
    thin = features.rasterize(((g, 1) for g, v in zip(pee.geometry, pee.mince) if v > 0), out_shape=shape_value, transform=transform, fill=0, dtype=np.uint8)
    inside = ids > 0
    n_uhrh = np.bincount(ids[inside])
    per = {"n": n_uhrh}
    for name, k in codes.items():
        per[name] = np.bincount(ids[inside & (mat == k)], minlength=len(n_uhrh))
    per["mince_sur_roc"] = np.bincount(ids[inside & (thin == 1) & (mat > 0)], minlength=len(n_uhrh))
    per = pd.DataFrame(per)
    per = per[per.n > 0]
    rows = []
    for t in _parse_reach(Path(f"{proj}/physitel/troncon.trl")):
        u = [x for x in t["uhrh_ids"] if x in per.index]
        if not u:
            continue
        s = per.loc[u].sum()
        row = {"region": reg, "troncon": int(t["id"]), "aire_m2": float(s.n) * RESOLUTION ** 2}
        for name in NAMES:
            row[name] = float(s[name] / s.n)
        row["mince_sur_roc"] = float(s.mince_sur_roc / s.n)
        row["couverture"] = float(sum(s[name] for name in NAMES) / s.n)
        rows.append(row)
    d = pd.DataFrame(rows)
    top = unknown.value_counts().head(5)
    print(f"{reg}: {len(d)} tronçons, {len(pee)} polygones | couverture médiane {d.couverture.median():.2f} | "
          + ", ".join(f"{n} {d[n].mean():.2f}" for n in NAMES) + f", mince sur roc {d.mince_sur_roc.mean():.2f}"
          + (f" | codes non classés : {dict(top)}" if len(top) else "") + f" | {time.time() - t0:.0f} s", flush=True)
    return d


def save(d: pd.DataFrame) -> None:
    """Fusionne le territoire dans le parquet dès qu'il est fini."""
    if os.path.exists(OUTPUT):
        old = pd.read_parquet(OUTPUT)
        d = pd.concat([old[~old.region.isin(d.region.unique())], d], ignore_index=True)
    d.to_parquet(OUTPUT, index=False)


def main(regions):
    for r in regions:
        save(build_territory(r))
    print(f"enregistré : {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main([a.lower() for a in sys.argv[1:]] or ["mont"]))
