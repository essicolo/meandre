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
