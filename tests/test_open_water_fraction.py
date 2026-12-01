"""Fraction d'eau libre indépendante du domaine chargé (`column.open_water_fraction`), audit du 2026-12-01.

Motif : `lake_fraction_raw` vaut la fraction d'eau pour tout tronçon qui n'est pas un lac (`physitel_loader.py`, `lake_frac = 1 si lac sinon lc_water`) et s'ajoutait à `f_water_raw`. Seule la base de l'Outaouais moyen porte la colonne (eau moyenne 0,10, somme bornée 0,32) ; en domaine provincial, l'intersection des attributs l'écarte. Un même tronçon avait donc deux fois plus d'eau libre simulé seul que dans la province.
"""
import pytest
import torch

from meandre.utils import settings


def _with(monkeypatch, **values):
    original = settings.get

    def get(key, *a, **k):
        return values[key] if key in values else original(key, *a, **k)

    monkeypatch.setattr(settings, "get", get)


def _fse(monkeypatch, law, with_lake_column):
    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case

    if law is not None:
        _with(monkeypatch, **{"column.open_water_fraction": law})
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, column_mode="hydrotel")
    case = synthetic_case(n_days=2)
    case["territorial"].physical["f_water_raw"] = torch.full((6,), 0.1)
    if with_lake_column:
        # Base de l'Outaouais moyen : la colonne répète la fraction d'eau des tronçons qui ne sont pas des lacs.
        case["territorial"].physical["lake_fraction_raw"] = torch.full((6,), 0.1)
    with torch.no_grad():
        model.simulate(**case)
    return model.vertical_column._static["soil"]["fse"].clone()


def test_default_is_the_former_sum():
    assert settings.get("column.open_water_fraction") == "water_and_lake"


def test_land_cover_fraction_does_not_depend_on_the_loaded_domain(monkeypatch):
    alone = _fse(monkeypatch, "land_cover", with_lake_column=True)
    province = _fse(monkeypatch, "land_cover", with_lake_column=False)
    assert torch.allclose(alone, province)
    assert torch.allclose(alone, torch.full_like(alone, 0.1))


def test_former_sum_doubles_open_water_when_the_column_exists(monkeypatch):
    alone = _fse(monkeypatch, None, with_lake_column=True)
    province = _fse(monkeypatch, None, with_lake_column=False)
    assert torch.allclose(alone, 2.0 * province)


def test_unknown_value_is_refused(monkeypatch):
    with pytest.raises(ValueError):
        _fse(monkeypatch, "lakes", with_lake_column=False)
