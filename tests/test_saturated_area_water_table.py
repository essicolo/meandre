"""Banc de l'aire saturée commandée par la nappe (`column.saturated_area_law = "water_table"`), écrit le 2026-11-25.

Motif : la part ruisselée (θ1/θs1)^b lit l'humidité de la couche de surface. Mesuré sur 2015-2024 (pluies de plus de 10 mm, mai à septembre) : le coefficient d'épisode observé vaut 0,017 bassin sec et 0,057 bassin humide, rapport 2,6 ; le modèle rend 0,013 et 0,031, rapport 1,8, et aucun exposant ne donne le contraste (1,3 à b = 4, 2,0 à b = 12) : pour ruisseler assez bassin humide il ruisselle trop bassin sec, et l'étiage paie la crue. La loi éprouvée ici prend l'aire saturée dans l'état de la nappe : cellules où a / tan(beta) ≥ L² / (2 h).
"""
import math

import numpy as np
import pandas as pd
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.utils import settings
from meandre.vertical.saturated_area import exceedance_fraction, saturated_fraction, saturation_index_at

FRACTIONS = (0.5, 0.2, 0.1, 0.05, 0.01, 0.001)


def _table(n):
    """Distribution exponentielle de l'indice au-dessus de 8 : la fraction de dépassement de λ vaut 0,5 exp(−(λ − 8) / 2)."""
    lam = torch.tensor([[8.0 + 2.0 * math.log(0.5 / f) for f in FRACTIONS]] * n, dtype=torch.float64)
    return lam, torch.log(torch.tensor(FRACTIONS, dtype=torch.float64))


def test_defaults_keep_the_surface_layer_law():
    assert settings.get("column.saturated_area_law") == "surface_layer"
    assert settings.get("column.saturation_index_table") is None


def test_fraction_matches_the_distribution_between_and_beyond_the_table():
    lam, log_f = _table(4)
    threshold = torch.tensor([7.0, 9.0, 12.5, 25.0], dtype=torch.float64)
    got = exceedance_fraction(threshold, lam, log_f)
    expected = torch.clamp(0.5 * torch.exp(-(threshold - 8.0) / 2.0), max=0.5)
    assert torch.allclose(got, expected, rtol=1e-9)


def test_saturated_fraction_follows_the_dupuit_criterion():
    lam, log_f = _table(3)
    length = torch.full((3,), 240.0, dtype=torch.float64)
    head = torch.tensor([0.0, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    got = saturated_fraction(head, length, lam, log_f)
    assert got[0] == 0.0 and got[1] < got[2]
    # Seuil ln(L² / (2 h)) : la fraction de la distribution exponentielle s'écrit en clair.
    for i in (1, 2):
        lam_star = math.log(240.0 ** 2 / (2.0 * float(head[i])))
        assert float(got[i]) == pytest.approx(min(0.5, 0.5 * math.exp(-(lam_star - 8.0) / 2.0)), rel=1e-9)
    g, = torch.autograd.grad(got.sum(), head)
    assert torch.isfinite(g).all() and g[1] > 0 and g[2] > 0


def test_table_is_matched_by_coordinates(tmp_path, monkeypatch):
    rows = [{"lon": -72.1234, "lat": 46.5, "lam_0.5": 8.0, "lam_0.1": 11.0, "lam_0.01": 15.0}, {"lon": -70.0, "lat": 47.0, "lam_0.5": 9.0, "lam_0.1": 12.0, "lam_0.01": 16.0}]
    path = tmp_path / "indice.parquet"
    pd.DataFrame(rows).to_parquet(path)
    monkeypatch.setenv("MEANDRE_TABLE_INDICE_SATURATION", str(path))
    lam, log_f = saturation_index_at(torch.tensor([[-70.0, 47.0], [-72.1234, 46.5], [-60.0, 50.0]]))
    assert torch.allclose(log_f, torch.log(torch.tensor([0.5, 0.1, 0.01])))
    assert lam[0].tolist() == [9.0, 12.0, 16.0] and lam[1].tolist() == [8.0, 11.0, 15.0]
    assert lam[2].tolist() == [8.5, 11.5, 15.5]


def _soil_day(saturated=None):
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05)
    n = 2
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(torch.float64).reshape(-1).expand(n).clone()
    if saturated is not None:
        p["saturated_fraction"] = saturated
    f = lambda x: torch.full((n,), float(x), dtype=torch.float64)
    m = bv.BV3C2Clone(n_substep=64)
    m.semi_implicite = True
    t = [f(0.30), f(0.30), f(0.30)]
    z = [p["z1"], p["z2"], p["z3"]]
    out = m(t[0], t[1], t[2], f(30.0), f(2.0), f(0.0), f(0.0), p)
    stock = lambda th: sum(z[i] * th[i] for i in range(3)) * 1000.0
    return out, p, stock(t), stock(out[4])


def test_rain_on_the_saturated_fraction_runs_off_and_the_balance_closes(monkeypatch):
    monkeypatch.delenv("MEANDRE_VSA_B", raising=False)
    ref, p, s0, s1 = _soil_day()
    sat = torch.tensor([0.0, 0.2], dtype=torch.float64)
    out, p, t0, t1 = _soil_day(sat)
    # Tronçon sans aire saturée : identique au sol sans la loi.
    assert torch.equal(out[0][0], ref[0][0]) and torch.equal(out[4][0][0], ref[4][0][0])
    # Tronçon saturé à 20 % : il ruisselle davantage et son sol reçoit moins.
    assert out[0][1] > ref[0][1] and t1[1] < s1[1]
    # Bilan de la fraction de sol : apport = variation de stock + sorties + évapotranspiration, des deux côtés.
    fsa = p["fsa"]
    surface_soil = lambda o: o[0] - 28.0 * p["fse"] - 30.0 * p["fsi"]   # production de surface moins l'eau libre (apport − ETP) et l'imperméable
    closure = lambda o, a, b: 30.0 * fsa - (b - a) * fsa - surface_soil(o) - o[1] - o[2] - 2.0 * fsa
    assert torch.allclose(closure(out, t0, t1), closure(ref, s0, s1), atol=1e-9)


def test_column_runs_off_more_when_the_water_table_is_high(tmp_path):
    """Colonne entière : la loi lit la nappe de la veille ; un état initial à nappe haute ruisselle plus que le même à nappe basse, et sans la loi rien ne change."""
    import polars as pl

    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case
    case = synthetic_case()
    coords = case["node_coords"]
    n = coords.shape[0]
    pl.DataFrame({"lon": coords[:, 0].numpy(), "lat": coords[:, 1].numpy(), "longueur_versant_grhq_m": [240.0] * n}).write_parquet(tmp_path / "l.parquet")
    pl.DataFrame({"lon": coords[:, 0].numpy(), "lat": coords[:, 1].numpy(), **{f"lam_{f:g}": [8.0 + 2.0 * math.log(0.5 / f)] * n for f in FRACTIONS}}).write_parquet(tmp_path / "i.parquet")
    keys = {"groundwater.dupuit_boussinesq": True, "groundwater.hillslope_length_table": str(tmp_path / "l.parquet"), "column.saturation_index_table": str(tmp_path / "i.parquet")}
    saved = {k: settings.get(k) for k in list(keys) + ["column.saturated_area_law"]}
    for k, v in keys.items():
        settings.override(k, v, force=True)

    def surface(law, s_gw_mm):
        settings.override("column.saturated_area_law", law, force=True)
        torch.manual_seed(0)
        model = HydroModel(n_nodes=n, n_forcing=6, use_temperature=False, use_aquifer=True)
        model.vertical_column.enable_free_water_table()
        state = case["initial_state"]
        state = type(state)(**{**state.__dict__, "S_gw": torch.full_like(state.S_gw, s_gw_mm)})
        with torch.no_grad():
            q = model.simulate(**{**case, "initial_state": state})[0]
        return q.sum()

    try:
        low, high = surface("water_table", 10.0), surface("water_table", 150.0)
        assert torch.isfinite(low) and torch.isfinite(high)
        assert high > low
        assert surface("surface_layer", 10.0) != low or surface("surface_layer", 150.0) != high
    finally:
        for k, v in saved.items():
            settings.override(k, v, force=True)
