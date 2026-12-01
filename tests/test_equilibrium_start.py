"""Banc du départ à l'équilibre (`column.equilibrium_start_days`), écrit le 2026-11-28.

Motif : chaque simulation qui ne poursuit pas la précédente remettait la teneur en eau des trois couches à 0,9 fois la porosité, y compris la mise en régime chaude de chaque époque. Avec le profil jusqu'au roc, la couche 3 fait 9 m en médiane : l'entraînement voyait à chaque époque une vidange artificielle de plusieurs années (1 290 mm de stock perdus en 25 ans sur le Saint-Laurent sud-ouest). Posé, le départ à froid répète les premiers jours du forçage, état conservé, jusqu'à ce que l'eau du sol varie d'un cycle au suivant de moins de la tolérance ; un état qui n'est pas un départ à froid garde ses teneurs en eau.
"""
import torch

from meandre.utils import settings


def _model():
    from meandre.model import HydroModel

    torch.manual_seed(0)
    return HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, column_mode="hydrotel")


def _first_day_theta(model, case):
    column = model.vertical_column
    original = column.column_step
    seen = []

    def spy(enriched, state, *args, **kwargs):
        seen.append(torch.stack([state.theta1, state.theta2, state.theta3]).clone())
        return original(enriched, state, *args, **kwargs)

    column.column_step = spy
    try:
        with torch.no_grad():
            _, final = model.simulate(**case)
    finally:
        column.column_step = original
    return seen, final


def _soil_water_mm(model, theta):
    soil = model.vertical_column._static["soil"]
    return 1000.0 * (theta[0] * soil["z1"] + theta[1] * soil["z2"] + theta[2] * soil["z3"])


def _with(monkeypatch, **values):
    original = settings.get

    def get(key, *a, **k):
        return values[key] if key in values else original(key, *a, **k)

    monkeypatch.setattr(settings, "get", get)


def test_default_is_off():
    assert settings.get("column.equilibrium_start_days") == 0


def test_default_resets_any_state_to_nine_tenths_of_porosity():
    from meandre.probes.field_outputs import synthetic_case

    case = synthetic_case()
    model = _model()
    _, final = _first_day_theta(model, case)
    seen, _ = _first_day_theta(model, dict(case, initial_state=final))
    porosity = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    torch.testing.assert_close(seen[0][2], 0.9 * porosity.porosity_3)


def test_cold_start_reaches_a_periodic_state(monkeypatch):
    from meandre.probes.field_outputs import synthetic_case

    _with(monkeypatch, **{"column.equilibrium_start_days": 150, "column.equilibrium_start_tolerance_mm": 0.5, "column.equilibrium_start_max_cycles": 200})
    case = synthetic_case()
    model = _model()
    seen, _ = _first_day_theta(model, case)
    start = seen[-150]
    # Le cycle suivant, parti de l'état d'équilibre, y revient à la tolérance près.
    warm = dict(case, initial_state=_state_from(start, case))
    end_theta = _end_theta(model, warm)
    change = (_soil_water_mm(model, end_theta) - _soil_water_mm(model, start)).abs().mean()
    assert float(change) < 0.5
    # L'état d'équilibre n'est pas le départ à 0,9 de la porosité.
    porosity = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    assert not torch.allclose(start[2], 0.9 * porosity.porosity_3, atol=1e-3)


def test_warm_state_keeps_its_water_when_on(monkeypatch):
    from meandre.probes.field_outputs import synthetic_case

    _with(monkeypatch, **{"column.equilibrium_start_days": 150, "column.equilibrium_start_tolerance_mm": 0.5, "column.equilibrium_start_max_cycles": 200})
    case = synthetic_case()
    model = _model()
    _, final = _first_day_theta(model, case)
    seen, _ = _first_day_theta(model, dict(case, initial_state=final))
    torch.testing.assert_close(seen[0], torch.stack([final.theta1, final.theta2, final.theta3]))


def _state_from(theta, case):
    import dataclasses

    return dataclasses.replace(case["initial_state"], theta1=theta[0].clone(), theta2=theta[1].clone(), theta3=theta[2].clone(), cold=False)


def _end_theta(model, case):
    with torch.no_grad():
        _, final = model.simulate(**case)
    return torch.stack([final.theta1, final.theta2, final.theta3])


def test_max_statistic_holds_every_reach(monkeypatch):
    """Sous column.equilibrium_start_statistic = max (audit du 2026-12-01), chaque tronçon, et non la seule moyenne, revient à la tolérance près après un cycle ; sous la moyenne, les passes du sol à tranches s'arrêtaient avec des tronçons variant encore de 64 à 281 mm par cycle."""
    from meandre.probes.field_outputs import synthetic_case

    assert settings.get("column.equilibrium_start_statistic") == "mean"
    _with(monkeypatch, **{"column.equilibrium_start_days": 150, "column.equilibrium_start_tolerance_mm": 0.5, "column.equilibrium_start_max_cycles": 200, "column.equilibrium_start_statistic": "max"})
    case = synthetic_case()
    model = _model()
    seen, _ = _first_day_theta(model, case)
    start = seen[-150]
    warm = dict(case, initial_state=_state_from(start, case))
    end_theta = _end_theta(model, warm)
    change = (_soil_water_mm(model, end_theta) - _soil_water_mm(model, start)).abs()
    assert float(change.max()) < 0.5
