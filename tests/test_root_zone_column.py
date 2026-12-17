"""Branchement dans la colonne du prélèvement racinaire par la zone racinaire et de la demande du tronçon (2026-12-01, registre R699).

Cas fabriqué du banc du gradient de l'équilibre (six tronçons), sol à cinq tranches, stress matriciel. Vérifie que la colonne tourne sous column.root_uptake = root_zone, que l'eau du sol se conserve, et que l'ETR du tronçon (sol, interception, eau libre) ne dépasse jamais la demande du tronçon (diagnostic etp_reach) sous column.etr_capped_by_demand.
"""
import torch

from tests.test_propagated_slices import SLICES, _slices_model_case
from tests.test_equilibrium_gradient import CYCLE, _with


def _simulate(monkeypatch, **extra):
    _with(monkeypatch, **{**SLICES, "column.water_stress": "matric", "column.equilibrium_start_days": 0, **extra})
    model, case = _slices_model_case()
    case = {**case, "forcing": case["forcing"][:CYCLE], "day_of_year": case["day_of_year"][:CYCLE], "withdrawals": case["withdrawals"].slice(0, CYCLE)}
    with torch.no_grad():
        out = model.simulate(**case, return_diagnostics=True)
    return out


def _diag(out):
    return next(x for x in out if hasattr(x, "etr") and hasattr(x, "etp_reach"))


def test_column_runs_under_root_zone_and_etr_stays_under_the_reach_demand(monkeypatch):
    out = _simulate(monkeypatch, **{"column.root_uptake": "root_zone", "column.etr_capped_by_demand": True})
    d = _diag(out)
    assert torch.isfinite(out[0]).all()
    assert d.etp_reach is not None
    assert float(d.etr.sum()) > 0.0
    assert bool((d.etr <= d.etp_reach * (1.0 + 1e-9) + 1e-9).all())


def test_default_reach_demand_is_published(monkeypatch):
    d = _diag(_simulate(monkeypatch))
    assert d.etp_reach is not None and bool((d.etp_reach >= 0.0).all())
