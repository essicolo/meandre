"""Banc de la nappe de départ lue dans une table (`groundwater.initial_depth_table`), écrit le 2026-11-26.

Motif : une simulation à froid part d'un stock de nappe nul, soit une surface libre à z_riv, puis la nappe s'enfonce pendant toute la simulation. Sur la Montérégie, la profondeur moyenne passe de 3,4 m en 2000 à 6,9 m en 2021, encore 0,2 m par an pendant la sélection 2019-2021. La table donne, par tronçon, la profondeur de départ extraite d'une simulation antérieure ; le stock initial s'en déduit par la même application affine que la colonne, S = (z_riv − z) × 1000 × Sy.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from meandre.utils.state import HydroState


def test_cold_state_is_marked_and_derived_states_are_not():
    cold = HydroState.zeros(4)
    assert cold.cold
    assert not cold.detach().cold
    assert not HydroState.from_tensor(cold.to_tensor()).cold


def _table(path, coords, depth):
    pd.DataFrame({"lon": coords[:, 0], "lat": coords[:, 1], "water_table_depth_m": depth}).to_parquet(path)


def test_depth_lookup_matches_coordinates_and_leaves_missing_reaches_unknown(tmp_path, monkeypatch):
    from meandre.vertical.hydrotel_column import initial_water_table_depth_at

    coords = np.array([[-73.1, 45.2], [-73.2, 45.3], [-73.3, 45.4]])
    _table(tmp_path / "nappe.parquet", coords[:2], np.array([4.5, 6.0]))
    monkeypatch.setenv("MEANDRE_NAPPE_DEPART", str(tmp_path / "nappe.parquet"))
    depth = initial_water_table_depth_at(torch.tensor(coords, dtype=torch.float32))
    assert depth[:2].tolist() == pytest.approx([4.5, 6.0])
    assert torch.isnan(depth[2])


def _first_day_storage(model, case):
    column = model.vertical_column
    original = column.column_step
    seen = []

    def spy(enriched, state, *args, **kwargs):
        seen.append(state.S_gw.clone())
        return original(enriched, state, *args, **kwargs)

    column.column_step = spy
    try:
        with torch.no_grad():
            _, final = model.simulate(**case)
    finally:
        column.column_step = original
    return seen[0], final


def _model():
    from meandre.model import HydroModel

    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
    model.vertical_column.enable_free_water_table(sy=0.05, z_riv=8.0)
    return model


def test_cold_start_takes_the_table_depth_and_default_is_unchanged(tmp_path, monkeypatch):
    from meandre.probes.field_outputs import synthetic_case

    case = synthetic_case()
    assert case["initial_state"].cold
    model = _model()
    first, _ = _first_day_storage(model, case)
    assert torch.all(first == 0.0), "sans table, le départ à froid garde un stock nul"

    coords = case["node_coords"].double().numpy()
    depth = np.array([3.0, 4.0, 5.0, 6.0, 7.0, np.nan])
    _table(tmp_path / "nappe.parquet", coords[:5], depth[:5])
    monkeypatch.setenv("MEANDRE_NAPPE_DEPART", str(tmp_path / "nappe.parquet"))
    first, final = _first_day_storage(_model(), case)
    expected = (8.0 - torch.tensor(depth[:5])) * 1000.0 * 0.05
    torch.testing.assert_close(first[:5].double(), expected, rtol=1e-6, atol=1e-6)
    # Le tronçon absent de la table garde le départ à froid.
    assert float(first[5]) == 0.0
    # La profondeur relue par la colonne est celle de la table.
    torch.testing.assert_close(8.0 - first[:5].double() / (1000.0 * 0.05), torch.tensor(depth[:5]), rtol=1e-6, atol=1e-6)

    # Un état qui n'est pas un départ à froid (suite d'une mise en régime) garde son stock.
    warm = dict(case, initial_state=final)
    first_warm, _ = _first_day_storage(_model(), warm)
    torch.testing.assert_close(first_warm, final.S_gw)


def test_table_without_water_table_is_refused(tmp_path, monkeypatch):
    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case

    case = synthetic_case()
    _table(tmp_path / "nappe.parquet", case["node_coords"].double().numpy(), np.full(6, 4.0))
    monkeypatch.setenv("MEANDRE_NAPPE_DEPART", str(tmp_path / "nappe.parquet"))
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
    with pytest.raises(ValueError, match="nappe libre"):
        with torch.no_grad():
            model.simulate(**case)


def test_extraction_writes_the_depth_of_the_chosen_day(tmp_path):
    from meandre.run.water_table_start import extract

    coords = np.array([[-73.1, 45.2], [-73.2, 45.3]], dtype=np.float32)
    dates = np.array(["2011-12-31", "2012-01-01", "2012-01-02"])
    depth = np.array([[5.0, 6.0], [5.1, 6.1], [5.2, 6.2]], dtype=np.float32)
    np.savez(tmp_path / "passe.npz", coords=coords)
    np.savez(tmp_path / "passe-journalier.npz", dates=dates, profondeur_nappe=depth)
    out = tmp_path / "nappe.parquet"
    extract([tmp_path / "passe.npz"], "2012-01-01", out)
    t = pd.read_parquet(out)
    assert list(t.columns) == ["lon", "lat", "water_table_depth_m"]
    assert t["water_table_depth_m"].tolist() == pytest.approx([5.1, 6.1])
    assert t["lon"].tolist() == pytest.approx(coords[:, 0].tolist())
