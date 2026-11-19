"""Sorties de la couche 3 par Darcy à paramètres appris : formes, lecture du TOML, sorties du champ en log10."""
import math

import torch

from meandre.spatial.field_network import SpatialFieldNetwork
from meandre.utils import settings
from meandre.vertical.soil_processes import FORMS, from_toml


def _ctx(theta, porosity=0.4):
    return {"theta": torch.tensor([theta]), "porosity": torch.tensor([porosity]), "sin_slope": torch.tensor([0.05]), "thickness": torch.tensor([2.0])}


def test_percolation_is_conductivity_times_relative_saturation_power():
    f = FORMS["PERC_POWER_LAW"][0]
    assert math.isclose(float(f(_ctx(0.4), {"k": 1e-3, "exponent": 7.0})), 1e-3, rel_tol=1e-5)
    assert math.isclose(float(f(_ctx(0.2), {"k": 1e-3, "exponent": 2.0})), 2.5e-4, rel_tol=1e-5)


def test_lateral_adds_slope_and_thickness():
    f = FORMS["BASE_SLOPE_POWER"][0]
    assert math.isclose(float(f(_ctx(0.2), {"k": 1e-2, "exponent": 2.0})), 1e-2 * 0.25 * 0.05 * 2.0, rel_tol=1e-5)


def test_hillslope_saturated_recession_matches_its_analytic_solution():
    """La nouvelle loi est lineaire en hauteur saturee : sa recession est exponentielle.

    Une loi de Boussinesq quadratique demanderait q proportionnel a h². Ce banc evite
    de donner ce nom a tort a la formule approuvee q = K_eff sin(pente) h / L.
    """
    f = FORMS["BASE_HILLSLOPE_SATURATED"][0]
    dt_h = 1.0
    k_sat = 2.4e-3  # m/h
    factor = 100.0
    slope = 0.05
    length = 1000.0
    porosity, fc, z = 0.45, 0.30, 2.0
    theta = torch.tensor([0.40])
    rate = factor * k_sat * slope / (length * (porosity - fc))
    for _ in range(24):
        ctx = {"theta": theta, "theta_fc": torch.tensor([fc]), "porosity": torch.tensor([porosity]),
               "thickness": torch.tensor([z]), "k_sat": torch.tensor([k_sat]),
               "sin_slope": torch.tensor([slope]), "hillslope_length_m": torch.tensor([length])}
        q = f(ctx, {"factor": factor})
        theta = theta - q * dt_h / z
    expected = fc + (0.40 - fc) * math.exp(-rate * 24.0)
    assert math.isclose(float(theta), expected, rel_tol=2e-3)


def test_hillslope_saturated_uses_length_and_effective_conductivity_factor():
    f = FORMS["BASE_HILLSLOPE_SATURATED"][0]
    ctx = _ctx(0.35) | {"theta_fc": torch.tensor([0.30]), "k_sat": torch.tensor([1e-3]),
                         "hillslope_length_m": torch.tensor([500.0])}
    q = f(ctx, {"factor": 20.0})
    expected = 20.0 * 1e-3 * 0.05 * ((0.35 - 0.30) * 2.0 / (0.4 - 0.30)) / 500.0
    assert math.isclose(float(q), expected, rel_tol=1e-5)


def test_gradient_with_respect_to_exponent_is_finite_in_a_dry_layer():
    c = torch.tensor([10.0], requires_grad=True)
    FORMS["PERC_POWER_LAW"][0](_ctx(0.0), {"k": 1e-3, "exponent": c}).sum().backward()
    assert torch.isfinite(c.grad).all()


def test_saturation_above_field_capacity_is_zero_at_field_capacity_and_one_at_saturation():
    f = FORMS["PERC_POWER_LAW"][0]
    prm = {"k": 1e-3, "exponent": 2.0, "saturation": "field_capacity"}
    ctx = _ctx(0.3) | {"theta_fc": torch.tensor([0.3])}
    assert float(f(ctx, prm)) < 1e-12
    assert math.isclose(float(f(_ctx(0.4) | {"theta_fc": torch.tensor([0.3])}, prm)), 1e-3, rel_tol=1e-5)
    assert math.isclose(float(f(_ctx(0.35) | {"theta_fc": torch.tensor([0.3])}, prm)), 2.5e-4, rel_tol=1e-4)


def test_saturation_option_survives_toml_reading():
    prof = from_toml({"process": [{"layer": 3, "kind": "percolation", "form": "PERC_POWER_LAW", "k": "k_vert_3", "exponent": "c_conn_3", "saturation": "field_capacity"}]})
    perc = prof.processes[0]
    assert perc.params["saturation"] == "field_capacity"
    assert perc.resolved({"k_vert_3": torch.ones(1), "c_conn_3": torch.ones(1)}).params["saturation"] == "field_capacity"


def test_toml_names_field_outputs_or_converts_numbers():
    prof = from_toml({"process": [
        {"layer": 3, "kind": "percolation", "form": "PERC_POWER_LAW", "k": "k_vert_3", "exponent": "c_conn_3"},
        {"layer": 3, "kind": "lateral", "form": "BASE_SLOPE_POWER", "k_mm_per_day": 24.0, "exponent": 3.0},
    ]})
    perc, lat = prof.processes
    assert perc.params == {"k": "k_vert_3", "exponent": "c_conn_3"}
    assert abs(lat.params["k"] - 1e-3) < 1e-15


def test_field_outputs_start_at_center_and_move_one_decade_per_unit():
    torch.manual_seed(0)
    net = SpatialFieldNetwork(n_territorial=3)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    coords, terr = torch.zeros(2, 2), torch.zeros(2, 3)
    sp = net(coords, terr)
    for name in ("k_vert_3", "k_lat_3", "c_conn_3", "hillslope_factor"):
        center = float(settings.get(f"field_constraints.log_center_{name}"))
        assert torch.allclose(getattr(sp, name), torch.full((2,), center), rtol=1e-5), name
    # Pente au centre : une décade par unité de sortie brute, mesurée par différence finie.
    names = [f for f in sp.__dataclass_fields__]
    j = names.index("k_vert_3")
    with torch.no_grad():
        net.fc_out.bias[j] = 1e-3
    up = float(net(coords, terr).k_vert_3[0].detach())
    center = float(settings.get("field_constraints.log_center_k_vert_3"))
    assert abs((math.log10(up) - math.log10(center)) / 1e-3 - 1.0) < 1e-2
