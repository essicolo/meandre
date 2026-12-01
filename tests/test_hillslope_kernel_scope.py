"""Portée du noyau de versant d'Hydrotel (`routing.hillslope_kernel_scope`), audit du 2026-12-01.

Motif : le noyau (hydrogramme géomorphologique du projet, jusqu'à dix jours, `model.py`) est posé par le pilote à chaque lancement et convolue toute la production, débit de base compris. Sous le sol à tranches, l'écoulement latéral de Dupuit porte déjà le transit du versant par sa longueur : le convoluer encore compte ce transit deux fois. Sous « surface », seul le ruissellement de surface est étalé.
"""
import pytest
import torch

from meandre.utils import settings

KERNEL = [0.2, 0.5, 0.3]


def _with(monkeypatch, **values):
    original = settings.get

    def get(key, *a, **k):
        return values[key] if key in values else original(key, *a, **k)

    monkeypatch.setattr(settings, "get", get)


def _run(monkeypatch, scope):
    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case

    if scope is not None:
        _with(monkeypatch, **{"routing.hillslope_kernel_scope": scope})
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, column_mode="hydrotel")
    model.set_hgm_kernel(torch.tensor([KERNEL] * 6))
    case = synthetic_case(n_days=40)
    produced, routed = [], []
    column, routing = model.vertical_column, model.routing
    step, route = column.column_step, routing.forward

    def spy_column(*a, **k):
        out = step(*a, **k)
        produced.append((out.lateral_inflow.detach().clone(), out.diag["prod_fast"].detach().clone()))
        return out

    def spy_routing(lateral_inflow, *a, **k):
        routed.append(lateral_inflow.detach().clone())
        return route(lateral_inflow, *a, **k)

    column.column_step = spy_column
    routing.forward = spy_routing
    with torch.no_grad():
        model.simulate(**case)
    return produced, routed


def _convolve(series, t):
    return sum(KERNEL[k] * series[t - k] for k in range(len(KERNEL)) if t - k >= 0)


def test_default_spreads_all_production():
    assert settings.get("routing.hillslope_kernel_scope") == "all"


def test_all_scope_convolves_the_whole_production(monkeypatch):
    produced, routed = _run(monkeypatch, None)
    lat = [p for p, _ in produced]
    for t in range(len(routed)):
        assert torch.allclose(routed[t], _convolve(lat, t), atol=1e-5)


def test_surface_scope_convolves_only_surface_runoff(monkeypatch):
    produced, routed = _run(monkeypatch, "surface")
    lat = [p for p, _ in produced]
    fast = [torch.minimum(f.clamp(min=0.0), p.clamp(min=0.0)) for p, f in produced]
    assert sum(float((p - f).sum()) for p, f in zip(lat, fast)) > 1.0, "le cas fabrique doit produire un ecoulement hors surface"
    for t in range(len(routed)):
        assert torch.allclose(routed[t], lat[t] - fast[t] + _convolve(fast, t), atol=1e-5)


def test_unknown_scope_is_refused(monkeypatch):
    with pytest.raises(ValueError):
        _run(monkeypatch, "base")
