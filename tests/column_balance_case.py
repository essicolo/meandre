"""Cas fabriqué du bilan d'eau de la colonne (tests/test_column_water_balance.py) : HydroModel avec la colonne d'Hydrotel, sol à six tranches jusqu'au roc, lit de la rivière, prélèvements et rejets souterrains, milieux humides, eau libre, imperméable et gel, réglages de la recette de l'audit du 2026-12-01.

`reaches` remplace les quatre tronçons du cas par des géométries données (tests/test_reach_water_creation.py) : une liste de dictionnaires dont les clés manquantes prennent les valeurs de DEFAULT_REACH, et dont `fields` impose des sorties du champ spatial (spatial.imposed_fields)."""
import math
import tomllib
from pathlib import Path

import pandas as pd
import torch

from meandre.routing.graph import synthetic_linear_graph
from meandre.routing.withdrawals import WithdrawalData
from meandre.spatial.territorial import TerritorialFeatures
from meandre.utils import settings
from meandre.utils.state import HydroState

RECIPE = Path(__file__).resolve().parents[1] / "experiments" / "unified-profile" / "recipe-profil-tranches-audit-1201.toml"
N = 4
# Quatre tronçons : sol seul sur 9 m de profil ; 30 % d'eau libre, roc à 1,5 m ; 10 % d'eau et 10 % d'imperméable, roc à 0,8 m ; 25 % d'imperméable, roc à 6 m.
BEDROCK_M = [9.0, 1.5, 0.8, 6.0]
HAND_M = [7.0, 0.5, 0.2, 2.0]
F_WATER = [0.0, 0.3, 0.1, 0.0]
F_URBAN = [0.0, 0.0, 0.1, 0.25]
WETLAND_KM2 = [0.2, 0.0, 0.15, 0.3]
# Prélèvement souterrain (m³/s, négatif retiré) : pompage sur les tronçons 0 et 1, rejet sur le tronçon 3.
GW_M3S = [-0.01, -0.03, 0.0, 0.005]
# theta_r de Carsel et Parrish (1988) : loam, loam sableux, loam limoneux, sable.
THETA_R = [0.078, 0.065, 0.067, 0.045]
AREA_PHYSICAL_KM2 = [10.0, 200.0, 20.0, 1000.0]
SLOPE = [0.02, 0.1, 0.08, 0.03]
HILLSLOPE_M = [241.0, 500.0, 200.0, 300.0]
DEFAULT_REACH = dict(bedrock_m=9.0, hand_m=7.0, f_water=0.0, f_urban=0.0, f_forest=0.5, f_agriculture=0.2, wetland_km2=0.0, gw_m3s=0.0, theta_r=0.078, area_physical_km2=10.0, area_local_km2=2.0, slope=0.02, hillslope_m=241.0, fields={}, coords=None)


def _reaches(reaches):
    if reaches is None:
        return [dict(DEFAULT_REACH, bedrock_m=BEDROCK_M[i], hand_m=HAND_M[i], f_water=F_WATER[i], f_urban=F_URBAN[i], wetland_km2=WETLAND_KM2[i], gw_m3s=GW_M3S[i], theta_r=THETA_R[i], area_physical_km2=AREA_PHYSICAL_KM2[i], slope=SLOPE[i], hillslope_m=HILLSLOPE_M[i]) for i in range(N)]
    return [dict(DEFAULT_REACH, **r) for r in reaches]


def _coords(n, reaches=None):
    """Coordonnées [lon, lat] des tronçons : celles du dictionnaire (`coords`) quand il en porte, sinon une grille fabriquée. Elles entrent dans le champ spatial (encodage de position) et appariement des tables par tronçon."""
    return torch.tensor([list(reaches[i]["coords"]) if reaches is not None and reaches[i].get("coords") is not None else [-73.0 + 0.1 * i, 45.0 + 0.05 * i] for i in range(n)])


COORDS = _coords(N)


def configure(tmp_path: Path, off: dict | None = None, reaches: list | None = None) -> dict:
    """Réglages de la recette de l'audit, tables par tronçon écrites dans tmp_path, départ à froid sans mise à l'équilibre ; `off` remplace des réglages de [column] ou [wetland], et une valeur None retire le réglage de la recette (défaut du code)."""
    rs = _reaches(reaches)
    coords = _coords(len(rs), rs)
    lon, lat = coords[:, 0].double().numpy(), coords[:, 1].double().numpy()
    pd.DataFrame(dict(lon=lon, lat=lat, depth_to_bedrock_m=[r["bedrock_m"] for r in rs])).to_parquet(tmp_path / "bedrock.parquet")
    pd.DataFrame(dict(lon=lon, lat=lat, river_depth_m=[r["hand_m"] for r in rs])).to_parquet(tmp_path / "hand.parquet")
    doc = tomllib.loads(RECIPE.read_text(encoding="utf-8"))
    doc["column"].update(bedrock_depth_table=str(tmp_path / "bedrock.parquet"), river_bed_hand_table=str(tmp_path / "hand.parquet"), equilibrium_start_days=0)
    doc["column"].pop("vg_texture_table")
    doc["groundwater"].pop("hillslope_length_table")
    for name in ("spatial", "lakes", "land_cover", "stations"):
        doc.pop(name)
    for key, value in (off or {}).items():
        section, name = key.split(".", 1)
        if value is None:
            doc[section].pop(name, None)
        else:
            doc[section][name] = value
    settings.configure(doc)
    return doc


def default_forcing(n_days: int, n: int, dry_summer: bool = False, start_day: int = 0) -> torch.Tensor:
    """Forçage fabriqué (jours, tronçons, 6) depuis le jour start_day de l'année (0 au 1er janvier) : pluie un jour sur deux et demi jusqu'à 25 mm, hiver à −15 °C en janvier, été à +20 °C ; sous `dry_summer`, aucune pluie du jour 182 au jour 258 de chaque année."""
    generator = torch.Generator().manual_seed(0)
    day = torch.arange(n_days, dtype=torch.float32) + start_day
    temperature = 2.5 - 17.5 * torch.cos(2.0 * math.pi * (day + 10.0) / 365.0)
    forcing = torch.zeros(n_days, n, 6)
    forcing[:, :, 0] = (torch.rand(n_days, n, generator=generator) < 0.4) * torch.rand(n_days, n, generator=generator) * 25.0
    if dry_summer:
        doy = day % 365
        forcing[(doy >= 182) & (doy < 258), :, 0] = 0.0
    forcing[:, :, 1] = temperature[:, None] - 5.0
    forcing[:, :, 2] = temperature[:, None] + 5.0
    forcing[:, :, 3] = (8.0 + 6.0 * torch.sin(2.0 * math.pi * (day - 80.0) / 365.0))[:, None]
    forcing[:, :, 4] = 2.0
    forcing[:, :, 5] = 0.6
    return forcing


def simulate(doc: dict, n_days: int, reaches: list | None = None, forcing: torch.Tensor | None = None, start_day: int = 0, theta_init_frac: float | None = None, land_cover: dict | None = None, phenology: dict | None = None):
    """Simule n_days jours depuis le jour start_day de l'année (0 au 1er janvier), teneurs de départ à theta_init_frac de la porosité (défaut du modèle, 0,9, si None) ; `land_cover` remplace des clés de l'occupation du sol passée à la colonne, `phenology` est celle d'un projet (load_phenology) ; rend (modèle, précipitation (jours, tronçons), SimDiagnostics)."""
    from meandre.model import HydroModel
    from meandre.vertical import soil_processes

    rs = _reaches(reaches)
    n = len(rs)
    col = lambda k: torch.tensor([float(r[k]) for r in rs])
    torch.manual_seed(0)
    model = HydroModel(n_nodes=n, n_forcing=6, use_temperature=False, column_mode="hydrotel", use_frost_rankinen=True, soil_frozen_gate=True, soil_clone_substep=int(doc["column"]["n_substeps"]))
    if theta_init_frac is not None:
        model.column_theta_init_frac = float(theta_init_frac)
    imposed = {}
    for name in sorted({k for r in rs for k in r["fields"]}):
        value = torch.tensor([float(r["fields"].get(name, float("nan"))) for r in rs])
        imposed[name] = (torch.nan_to_num(value), torch.isfinite(value))
    if imposed:
        model.spatial_encoder.imposed_values = imposed
    column = model.vertical_column
    full = lambda x: torch.full((n,), float(x))
    column.set_land_cover({"f_water_raw": col("f_water"), "f_urban_raw": col("f_urban"), "f_forest_raw": col("f_forest"), "f_agriculture_raw": col("f_agriculture"), "wet_a_raw": col("wetland_km2"), "wet_dra_fr_raw": full(0.3), "frac_raw": full(0.8), "wetdnor_raw": full(0.2), "wetdmax_raw": full(0.3), "ksat_bs_raw": full(0.5), "c_ev_raw": full(0.6), "c_prod_raw": full(10.0), **(land_cover or {})})
    if phenology is not None:
        column.set_phenology(phenology)
    residual = col("theta_r")
    column.set_vg_residual(residual, residual)
    column.soil_profile = soil_processes.from_toml(doc["soil"])
    if forcing is None:
        forcing = default_forcing(n_days, n, start_day=start_day)
    territorial = TerritorialFeatures.zeros(n_nodes=n, n_features=17)
    territorial.physical["area_km2_physical"] = col("area_physical_km2")
    territorial.physical["area_km2_local"] = col("area_local_km2")
    territorial.physical["slope_fraction"] = col("slope")
    territorial.physical["hillslope_length_m"] = col("hillslope_m")
    # Milieux humides 10 % au-dessus de leur volume normal : aire × part × profondeur normale × 1,1.
    territorial.physical["wet_vol_init_raw"] = col("wetland_km2") * 1e6 * 0.8 * 0.2 * 1.1
    withdrawals = WithdrawalData(net=torch.zeros(n_days, n), net_gw=col("gw_m3s")[None, :].expand(n_days, n).clone())
    with torch.no_grad():
        _, _, diag = model.simulate(forcing=forcing, initial_state=HydroState.zeros(n), graph=synthetic_linear_graph(n, tau_days=1), node_coords=_coords(n, rs), territorial=territorial, withdrawals=withdrawals, day_of_year=(torch.arange(n_days) + start_day) % 365 + 1, return_diagnostics=True)
    return model, forcing[:, :, 0], diag
