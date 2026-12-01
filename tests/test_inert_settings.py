"""Réglages posés sans effet sous le sol à tranches (`meandre/vertical/inert_settings.py`), audit du 2026-12-01, défaut 12.

Motif : la recette du 1er décembre posait column.lateral_transmissivity = hydrostatic, un écoulement latéral sur la couche 2 et toute la section [groundwater] de la nappe libre, alors que sous column.deep_slices et sans nappe libre aucun module ne les lit. Le code se taisait.
"""
from meandre.utils import settings
from meandre.vertical import soil_processes
from meandre.vertical.inert_settings import inert_settings

TWO_LAYERS = soil_processes.from_toml({"layers": 3, "process": [{"layer": 2, "kind": "lateral", "form": "BASE_DUPUIT", "factor": "hillslope_factor"}, {"layer": 3, "kind": "lateral", "form": "BASE_DUPUIT", "factor": "hillslope_factor"}]})
LAYER3 = soil_processes.from_toml({"layers": 3, "process": [{"layer": 3, "kind": "lateral", "form": "BASE_DUPUIT", "factor": "hillslope_factor"}]})


def _configure(monkeypatch, sections):
    # Etat global des reglages remplace pour la duree du test, puis rendu par monkeypatch.
    for s in settings.SCHEMA.values():
        monkeypatch.delenv(s.env, raising=False)
    monkeypatch.setattr(settings, "_configured", {})
    monkeypatch.setattr(settings, "_file_keys", set())
    settings.configure(sections)


def test_recipe_of_december_first_is_flagged(monkeypatch):
    _configure(monkeypatch, {"column": {"deep_slices": 6, "lateral_transmissivity": "hydrostatic"}, "groundwater": {"water_table": False, "aquifer": False, "free_recession": True, "specific_yield": 0.05, "exponent": 2.0, "dupuit_boussinesq": True, "rock_table": "x.parquet", "water_table_coupling": 0.5}})
    text = " | ".join(inert_settings(TWO_LAYERS))
    for word in ("lateral_transmissivity", "couche 2", "free_recession", "rock_table", "specific_yield", "exponent", "dupuit_boussinesq", "water_table_coupling"):
        assert word in text, word


def test_clean_recipe_is_silent(monkeypatch):
    _configure(monkeypatch, {"column": {"deep_slices": 6}, "groundwater": {"water_table": False, "aquifer": False, "hillslope_length_table": "x.parquet"}})
    assert inert_settings(LAYER3) == []


def test_water_table_settings_are_live_with_the_water_table(monkeypatch):
    _configure(monkeypatch, {"groundwater": {"water_table": True, "specific_yield": 0.05}})
    assert inert_settings(None) == []
