"""Infiltration par le fond du milieu humide isolé (`wetland.seepage_destination`), audit du 2026-12-01.

Motif : `meandre/hydrotel/wetland.py` ajoutait l'infiltration du fond, k (mm/h) × surface × 24 h, à la production du tronçon le jour même. Avec la conductivité de fond des projets (0,5 mm/h, soit 12 mm/j), un milieu humide à sa profondeur normale de 0,2 m se vide ainsi vers la rivière en moins de trois semaines, sans passer par le sol. Sous `soil`, l'eau infiltrée entre dans le compartiment sous le milieu humide (première tranche du sol profond, ou couche 2), plafonnée par son espace poreux libre.
"""
import torch

from meandre.hydrotel.wetland import calcul_milieu_humide_isole, wetland_geom_vec
from meandre.utils import settings

D = torch.float64


def _with(monkeypatch, **values):
    original = settings.get

    def get(key, *a, **k):
        return values[key] if key in values else original(key, *a, **k)

    monkeypatch.setattr(settings, "get", get)


def f(x, n=1):
    return torch.full((n,), float(x), dtype=D)


def _geometry():
    # Géométrie des projets : 0,5 km² de milieu humide, profondeurs normale 0,2 m et maximale 0,3 m, part 0,8.
    return wetland_geom_vec(f(0.5), f(0.3), f(0.8), f(0.2))


def _step(volume, prod_mm=0.0, k=0.5, c_prod=10.0, capacity=None, evp=0.0):
    A, B, wetnvol, wetmxvol = _geometry()
    return calcul_milieu_humide_isole(volume, f(0.0), f(evp), f(prod_mm), f(1000.0), f(0.3), A, B, wetnvol, wetmxvol, f(k), f(0.6), f(c_prod), seepage_capacity_m3=capacity)


def test_default_sends_seepage_to_the_reach():
    assert settings.get("wetland.seepage_destination") == "reach"


def test_reach_destination_is_the_hydrotel_formula():
    _, _, wetnvol, _ = _geometry()
    v = wetnvol * 1.2
    vol, sep, _, out, prod, _ = _step(v, prod_mm=3.0)
    assert float(sep[0]) > 0.0
    assert torch.allclose(prod, out / (1000.0 * 10.0) + sep / (1000.0 * 10.0))


def test_soil_destination_keeps_seepage_out_of_the_reach(monkeypatch):
    _with(monkeypatch, **{"wetland.seepage_destination": "soil"})
    _, _, wetnvol, _ = _geometry()
    v0 = wetnvol * 1.2
    vol, sep, flwi, out, prod, ev = _step(v0, prod_mm=3.0, evp=2.0)
    assert float(sep[0]) > 0.0
    assert torch.allclose(prod, out / (1000.0 * 10.0))
    # Bilan du réservoir : stock initial + entrée = stock final + sortie + infiltration + évaporation.
    assert torch.allclose(v0 + flwi, vol + out + sep + ev)


def test_soil_destination_is_capped_by_free_pore_space(monkeypatch):
    _with(monkeypatch, **{"wetland.seepage_destination": "soil"})
    _, _, wetnvol, _ = _geometry()
    v0 = wetnvol * 1.2
    free, _, _, _, _, _ = _step(v0)
    full = _step(v0, capacity=f(0.0))
    capped = _step(v0, capacity=f(100.0))
    assert float(full[1][0]) == 0.0
    assert abs(float(capped[1][0]) - 100.0) < 1e-9
    # L'eau qui ne s'infiltre pas demeure dans le réservoir.
    assert float(full[0][0]) > float(free[0])


def test_continuous_outflow_residence_time_is_c_prod(monkeypatch):
    """Sans infiltration ni évaporation, l'excédent au-dessus du volume normal décroît d'un facteur 1 − 1/c_prod par jour : temps de séjour c_prod jours, sortie continue."""
    _with(monkeypatch, **{"wetland.outflow_law": "continuous"})
    _, _, wetnvol, wetmxvol = _geometry()
    v = wetmxvol * 1.3
    flows = []
    for _ in range(60):
        v, _, _, out, _, _ = _step(v, k=0.0)
        flows.append(float(out[0]))
    excess0 = float(wetmxvol[0] - wetnvol[0])
    # Après la surverse du premier jour, l'excédent restant suit (1 − 1/10)^n.
    excess = [(float(v[0]) - float(wetnvol[0]))]
    assert abs(excess[0] - excess0 * 0.9 ** 60) / (excess0 * 0.9 ** 60) < 1e-6
    # Sortie décroissante après la surverse, sans saut vers le haut.
    assert all(b <= a + 1e-9 for a, b in zip(flows[1:], flows[2:]))
    residence = sum(flows[1:]) / flows[1]
    assert 8.0 < residence < 12.0


def _column_day(monkeypatch, destination, deep_slices):
    """Un jour de simulation du petit domaine fabriqué, milieu humide sur tous les tronçons : production du tronçon, eau du sol (mm sur le tronçon) et volume du milieu humide (mm)."""
    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case

    _with(monkeypatch, **{"wetland.seepage_destination": destination, "column.deep_slices": deep_slices, **({"column.retention": "van_genuchten"} if deep_slices else {})})
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, column_mode="hydrotel")
    n = 6
    model.vertical_column.set_land_cover({"wet_a_raw": torch.full((n,), 0.2), "wet_dra_fr_raw": torch.full((n,), 0.3), "frac_raw": torch.full((n,), 0.8), "wetdnor_raw": torch.full((n,), 0.2), "wetdmax_raw": torch.full((n,), 0.3), "ksat_bs_raw": torch.full((n,), 0.5), "c_ev_raw": torch.full((n,), 0.6), "c_prod_raw": torch.full((n,), 10.0)})
    if deep_slices:
        from meandre.vertical import soil_processes

        model.vertical_column.soil_profile = soil_processes.from_toml({"layers": 3, "process": [{"layer": 3, "kind": "lateral", "form": "BASE_DUPUIT", "factor": "hillslope_factor"}]})
    case = synthetic_case(n_days=3)
    # Milieu humide 10 % au-dessus de son volume normal au départ : 0,2 km² × 0,8 × 0,2 m × 1,1.
    case["territorial"].physical["wet_vol_init_raw"] = torch.full((n,), 0.2e6 * 0.8 * 0.2 * 1.1)
    case["territorial"].physical["hillslope_length_m"] = torch.full((n,), 241.0)
    column = model.vertical_column
    original = column.column_step
    seen = []

    def spy(enriched, state, *args, **kwargs):
        out = original(enriched, state, *args, **kwargs)
        seen.append((out.lateral_inflow.detach().clone(), column._aux.wet_vol.detach().clone(), out.state))
        return out

    column.column_step = spy
    try:
        with torch.no_grad():
            model.simulate(**case)
    finally:
        column.column_step = original
    soil = column._static["soil"]
    w = column._static["wetland"]
    prod, wet_vol, state = seen[0]
    water = 1000.0 * (state.theta1 * soil["z1"] + state.theta2 * soil["z2"] + state.theta3 * soil["z3"]) * soil["fsa"]
    return prod, water, wet_vol / (w["hru_ha"] * 10.0)


import pytest


@pytest.mark.parametrize("deep_slices", [0, 6])
def test_column_moves_seepage_from_reach_to_soil_without_loss(monkeypatch, deep_slices):
    """Premier jour : tout est identique jusqu'au milieu humide ; l'eau que le tronçon ne reçoit plus se retrouve dans le sol, au millième de mm près."""
    prod_r, soil_r, wet_r = _column_day(monkeypatch, "reach", deep_slices)
    prod_s, soil_s, wet_s = _column_day(monkeypatch, "soil", deep_slices)
    moved = prod_r - prod_s
    assert float(moved.min()) > 0.01
    assert torch.allclose(soil_s - soil_r + wet_s - wet_r, moved, atol=1e-3)
