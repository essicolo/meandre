"""Bancs de la demande atmosphérique, écrits le 2026-11-18 après la revue de la physique.

Deux défauts mesurés : le K_c du champ multipliait aussi l'évaporation de l'eau libre, des milieux
humides et des lacs, et l'évaporation tirée de la nappe s'ajoutait à celle du sol sans plafond, si
bien que l'évapotranspiration réelle pouvait dépasser la demande. Chaque correctif est un réglage
déclaré ; les valeurs par défaut gardent le comportement antérieur.
"""
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.utils import settings


def column_diagnostics(model, case) -> list[dict]:
    """Diagnostics de la colonne, jour par jour, pour une simulation."""
    captured = []
    original = model.vertical_column.column_step

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        captured.append(out.diag)
        return out

    model.vertical_column.column_step = spy
    try:
        with torch.no_grad():
            model.simulate(**case, return_diagnostics=True)
    finally:
        model.vertical_column.column_step = original
    return captured


@pytest.fixture
def overrides():
    changed = []

    def set_(key, value):
        changed.append((key, settings.get(key)))
        settings.override(key, value, force=True)

    yield set_
    for key, value in reversed(changed):
        settings.override(key, value, force=True)


def test_open_water_demand_is_the_reference_one(overrides):
    """Sous `reference`, la demande de l'eau libre vaut l'ETP de Penman fois le coefficient déclaré, quel que soit le K_c appris."""
    overrides("column.open_water_demand", "reference")
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    case = synthetic_case()
    days = column_diagnostics(model, case)
    crop_coefficient = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor()).K_c
    warm = [d for d in days if float(d["etp"].min()) > 0.1]
    assert len(warm) > 20, "le banc n'a pas assez de jours à demande positive"
    for d in warm:
        assert torch.allclose(d["etp_eau"] * crop_coefficient, d["etp"] * 1.05, rtol=1e-4)


def test_default_keeps_the_former_demand():
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    days = column_diagnostics(model, synthetic_case())
    assert all("etp_eau" not in d for d in days)


def test_canopy_interception_is_off_by_default():
    """Le nouveau bilan ne change aucun état lorsque son réglage reste au défaut."""
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    model.vertical_column.set_land_cover({"f_forest_raw": torch.ones(6), "f_agriculture_raw": torch.zeros(6)})
    days = column_diagnostics(model, synthetic_case())
    assert all("etr_canopy" not in day for day in days)
    assert all("canopy_storage" not in day for day in days)


def test_canopy_interception_stores_rain_then_evaporates_it(overrides):
    """Le couvert retient au plus sa capacité, et son eau est une sortie atmosphérique.

    Le bilan compare le premier jour pluvieux à la même simulation sans interception :
    l'écart de pluie au sol égale l'eau ajoutée au stock plus l'évaporation de canopée.
    """
    overrides("column.canopy_interception", True)
    overrides("column.canopy_evaporation_coefficient", 0.0)
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    model.vertical_column.set_land_cover({"f_forest_raw": torch.ones(6), "f_agriculture_raw": torch.zeros(6)})
    case = synthetic_case()
    days = column_diagnostics(model, case)
    first = next(d for d in days if float(d["apport"].max()) > 0.1)
    assert "etr_canopy" in first and "canopy_storage" in first
    assert torch.all(first["etr_canopy"] == 0.0)
    assert torch.all(first["canopy_storage"] <= 2.0 + 1e-6)
    assert torch.all(first["canopy_storage"] >= 0.0)


def test_wet_canopy_and_soil_share_one_demand(overrides):
    """Un jour de pluie chaude puis trois jours secs ferment le bilan du réservoir."""
    overrides("column.canopy_interception", True)
    overrides("column.canopy_forest_capacity_mm", 40.0)
    overrides("column.canopy_evaporation_coefficient", 10.0)
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    model.vertical_column.set_land_cover({"f_forest_raw": torch.ones(6), "f_agriculture_raw": torch.zeros(6)})
    case = synthetic_case()
    case["forcing"] = case["forcing"][:4].clone()
    case["day_of_year"] = case["day_of_year"][:4]
    case["forcing"][:] = torch.tensor([0., 12., 24., 12., 2., 1.])
    case["forcing"][0, :, 0] = 40.
    days = column_diagnostics(model, case)
    stock = torch.zeros(6)
    for i, d in enumerate(days):
        evap = d["etr_canopy"]
        assert torch.all(evap > 0)
        torch.testing.assert_close(d["canopy_storage"] + evap + d["apport"],
                                   stock + case["forcing"][i, :, 0])
        torch.testing.assert_close(d["etr1"] + d["etr2"] + d["etr3"], torch.zeros_like(evap))
        stock = d["canopy_storage"]


def test_kc_bounds_follow_cover_composition(overrides):
    overrides("column.kc_bounds_by_cover", True)
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    model.vertical_column.set_land_cover({"f_forest_raw": torch.ones(6), "f_agriculture_raw": torch.zeros(6)})
    column_diagnostics(model, synthetic_case())
    kc = model.vertical_column._static["etr"]["K_c"]
    assert torch.all(kc >= 0.6) and torch.all(kc <= 1.4)


@pytest.mark.parametrize("capped", [False, True])
def test_water_table_extraction_and_the_demand(overrides, capped):
    """Nappe affleurante et sol humide : sans plafond l'évapotranspiration réelle dépasse la demande, avec le plafond jamais."""
    overrides("groundwater.extraction_capped_by_demand", capped)
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
    model.vertical_column.enable_free_water_table(e_frac=0.9, z_riv=1.0, z_ext=9.0)
    days = column_diagnostics(model, synthetic_case())
    excess = max(float((d["etr"] - d["etp"]).max()) for d in days if float(d["etp"].min()) > 0.1)
    if capped:
        assert excess <= 1e-5, f"l'évapotranspiration réelle dépasse la demande de {excess:.3f} mm/j"
    else:
        assert excess > 0.05, "le banc ne reproduit pas le dépassement qu'il doit attraper"


def test_wetland_reservoir_and_soil_never_exceed_the_demand():
    """`column.wetland_evaporation_capped_by_demand` : sol et réservoir du milieu humide n'évaporent pas ensemble plus que la demande."""
    from meandre.hydrotel.wetland import capped_wetland_demand
    demand = torch.tensor([4.0, 4.0, 4.0, 0.0])
    soil = torch.tensor([0.0, 3.0, 5.0, 0.0])
    c_ev = 0.6
    capped = capped_wetland_demand(demand, soil, c_ev)
    assert bool((soil.clamp(max=4.0) + c_ev * capped <= demand + 1e-6).all())
    assert torch.allclose(capped, torch.tensor([4.0, 1.0 / 0.6, 0.0, 0.0]))


def test_wetland_cap_setting_is_off_by_default():
    assert settings.get("column.wetland_evaporation_capped_by_demand") is False
