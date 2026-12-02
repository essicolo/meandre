"""Cas fabriqué du bilan d'eau de la colonne (tests/test_column_water_balance.py) : HydroModel avec la colonne d'Hydrotel, sol à six tranches jusqu'au roc, lit de la rivière, prélèvements et rejets souterrains, milieux humides, eau libre, imperméable et gel, réglages de la recette de l'audit du 2026-12-01."""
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
COORDS = torch.tensor([[-73.0 + 0.1 * i, 45.0 + 0.05 * i] for i in range(N)])
# Quatre tronçons : sol seul sur 9 m de profil ; 30 % d'eau libre, roc à 1,5 m ; 10 % d'eau et 10 % d'imperméable, roc à 0,8 m ; 25 % d'imperméable, roc à 6 m.
BEDROCK_M = [9.0, 1.5, 0.8, 6.0]
HAND_M = [7.0, 0.5, 0.2, 2.0]
F_WATER = [0.0, 0.3, 0.1, 0.0]
F_URBAN = [0.0, 0.0, 0.1, 0.25]
WETLAND_KM2 = [0.2, 0.0, 0.15, 0.3]
# Prélèvement souterrain (m³/s, négatif retiré) : pompage sur les tronçons 0 et 1, rejet sur le tronçon 3.
GW_M3S = [-0.01, -0.03, 0.0, 0.005]


def configure(tmp_path: Path, off: dict | None = None) -> dict:
    """Réglages de la recette de l'audit, tables par tronçon écrites dans tmp_path, départ à froid sans mise à l'équilibre ; `off` remplace des réglages de [column] ou [wetland]."""
    lon, lat = COORDS[:, 0].double().numpy(), COORDS[:, 1].double().numpy()
    pd.DataFrame(dict(lon=lon, lat=lat, depth_to_bedrock_m=BEDROCK_M)).to_parquet(tmp_path / "bedrock.parquet")
    pd.DataFrame(dict(lon=lon, lat=lat, river_depth_m=HAND_M)).to_parquet(tmp_path / "hand.parquet")
    doc = tomllib.loads(RECIPE.read_text(encoding="utf-8"))
    doc["column"].update(bedrock_depth_table=str(tmp_path / "bedrock.parquet"), river_bed_hand_table=str(tmp_path / "hand.parquet"), equilibrium_start_days=0)
    doc["column"].pop("vg_texture_table")
    doc["groundwater"].pop("hillslope_length_table")
    for name in ("spatial", "lakes", "land_cover", "stations"):
        doc.pop(name)
    for key, value in (off or {}).items():
        section, name = key.split(".", 1)
        doc[section][name] = value
    settings.configure(doc)
    return doc


def simulate(doc: dict, n_days: int):
    """Simule n_days jours depuis le 1er janvier ; rend (modèle, précipitation (jours, tronçons), SimDiagnostics)."""
    from meandre.model import HydroModel
    from meandre.vertical import soil_processes

    torch.manual_seed(0)
    model = HydroModel(n_nodes=N, n_forcing=6, use_temperature=False, column_mode="hydrotel", use_frost_rankinen=True, soil_frozen_gate=True, soil_clone_substep=int(doc["column"]["n_substeps"]))
    column = model.vertical_column
    full = lambda x: torch.full((N,), float(x))
    column.set_land_cover({"f_water_raw": torch.tensor(F_WATER), "f_urban_raw": torch.tensor(F_URBAN), "f_forest_raw": full(0.5), "f_agriculture_raw": full(0.2), "wet_a_raw": torch.tensor(WETLAND_KM2), "wet_dra_fr_raw": full(0.3), "frac_raw": full(0.8), "wetdnor_raw": full(0.2), "wetdmax_raw": full(0.3), "ksat_bs_raw": full(0.5), "c_ev_raw": full(0.6), "c_prod_raw": full(10.0)})
    # theta_r de Carsel et Parrish (1988) : loam, loam sableux, loam limoneux, sable.
    residual = torch.tensor([0.078, 0.065, 0.067, 0.045])
    column.set_vg_residual(residual, residual)
    column.soil_profile = soil_processes.from_toml(doc["soil"])
    generator = torch.Generator().manual_seed(0)
    day = torch.arange(n_days, dtype=torch.float32)
    # Hiver puis dégel : moyenne de −15 °C en janvier, +20 °C en juillet.
    temperature = 2.5 - 17.5 * torch.cos(2.0 * math.pi * (day + 10.0) / 365.0)
    forcing = torch.zeros(n_days, N, 6)
    forcing[:, :, 0] = (torch.rand(n_days, N, generator=generator) < 0.4) * torch.rand(n_days, N, generator=generator) * 25.0
    forcing[:, :, 1] = temperature[:, None] - 5.0
    forcing[:, :, 2] = temperature[:, None] + 5.0
    forcing[:, :, 3] = (8.0 + 6.0 * torch.sin(2.0 * math.pi * (day - 80.0) / 365.0))[:, None]
    forcing[:, :, 4] = 2.0
    forcing[:, :, 5] = 0.6
    territorial = TerritorialFeatures.zeros(n_nodes=N, n_features=17)
    territorial.physical["area_km2_physical"] = torch.tensor([10.0, 200.0, 20.0, 1000.0])
    territorial.physical["area_km2_local"] = full(2.0)
    territorial.physical["slope_fraction"] = torch.tensor([0.02, 0.1, 0.08, 0.03])
    territorial.physical["hillslope_length_m"] = torch.tensor([241.0, 500.0, 200.0, 300.0])
    # Milieux humides 10 % au-dessus de leur volume normal : aire × part × profondeur normale × 1,1.
    territorial.physical["wet_vol_init_raw"] = torch.tensor(WETLAND_KM2) * 1e6 * 0.8 * 0.2 * 1.1
    withdrawals = WithdrawalData(net=torch.zeros(n_days, N), net_gw=torch.tensor(GW_M3S)[None, :].expand(n_days, N).clone())
    with torch.no_grad():
        _, _, diag = model.simulate(forcing=forcing, initial_state=HydroState.zeros(N), graph=synthetic_linear_graph(N, tau_days=1), node_coords=COORDS, territorial=territorial, withdrawals=withdrawals, day_of_year=torch.arange(n_days) % 365 + 1, return_diagnostics=True)
    return model, forcing[:, :, 0], diag
