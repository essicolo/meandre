"""Ruissellement des aires saturées calculé une fois par jour : sous une fonte constante, la couche de surface oscille d'un jour à l'autre.

Mesuré le 4 décembre 2026 : une erreur sur theta1 se multipliait par -5 à -21 en un jour de dégel (98 tronçons sur 160), ce qui emballait le gradient entre blocs. Avec `column.slices_substep_runoff`, la part saturée suit la teneur en eau à chaque sous-pas.
"""
import pytest
import torch

from meandre.utils import settings
from tests.test_river_bed_learned import N, build


@pytest.fixture(autouse=True)
def _restore():
    yield
    for k in ("column.slices_substep_runoff", "column.river_bed_learned"):
        settings.override(k, False, force=True)


def surface_series(tmp_path, substep, days=16, melt_mm=45.0):
    model, kw = build(tmp_path, False)
    settings.override("column.slices_substep_runoff", substep, force=True)
    forcing = torch.zeros(days, N, 6)
    forcing[:, :, 0] = melt_mm
    forcing[:, :, 1:3] = torch.tensor([6.0, 12.0])
    forcing[:, :, 3] = 3.0
    forcing[:, :, 4] = 2.0
    forcing[:, :, 5] = 0.9
    state, out, q_total = kw["initial_state"], [], 0.0
    with torch.no_grad():
        for d in range(days):
            q, state = model.simulate(forcing=forcing[d:d + 1], initial_state=state, graph=kw["graph"], node_coords=kw["node_coords"], territorial=kw["territorial"], withdrawals=kw["withdrawals"].slice(d, d + 1), day_of_year=torch.tensor([180 + d]), continue_state=d > 0)[:2]
            state = state.detach()
            out.append(state.theta1.clone())
    return torch.stack(out)


def zigzag(series):
    """Amplitude des allers-retours : part des variations journalières annulées le lendemain."""
    d = series[1:] - series[:-1]
    return float((d[1:] * d[:-1] < 0).float().mul(torch.minimum(d[1:].abs(), d[:-1].abs())).amax())


def test_surface_layer_does_not_oscillate_under_constant_supply(tmp_path):
    daily, substep = zigzag(surface_series(tmp_path, False)), zigzag(surface_series(tmp_path, True))
    print(f"amplitude des allers-retours de theta1 : une fois par jour {daily:.4f}, a chaque sous-pas {substep:.4f}")
    assert daily > 0.01
    assert substep < 0.25 * daily


@pytest.mark.parametrize("start", [90, 150])
def test_water_balance_closes(tmp_path, start):
    """Toute l'eau du jour est infiltrée ou ruisselée : la part retranchée à un sous-pas ne doit pas l'être de nouveau au suivant."""
    from meandre.run.water_balance import column_water_balance
    from tests.column_balance_case import configure, default_forcing, simulate

    reach = dict(bedrock_m=6.0, hand_m=8.0, slope=0.02, hillslope_m=250.0, theta_r=0.065, area_physical_km2=5.0)
    doc = configure(tmp_path, off={"column.slices_substep_runoff": True, "column.compile_slices": False, "column.interlayer_conductivity": "geometric"}, reaches=[reach])
    try:
        model, rain, diag = simulate(doc, 20, reaches=[reach], forcing=default_forcing(20, 1, start_day=start), start_day=start, theta_init_frac=0.9)
    finally:
        settings._configured.clear()
    soil = {k: v for k, v in model.vertical_column._static["soil"].items() if k in ("z1", "z2", "z3", "fsa")}
    terms = column_water_balance(diag, soil, rain)
    error = float(terms["erreur"][0] / terms["precipitation"][0])
    print(f"bilan depart jour {start} : {error:.2e} de la precipitation")
    assert abs(error) < 1e-4
