"""Banc de la remontée capillaire de la nappe vers la couche 3 (`groundwater.capillary_rise = "darcy"`), écrit le 2026-11-26.

Motif : l'extraction directe de la nappe par les racines était une rampe empirique 0,15 × ETP × (1 − z / 6 m), sans lien avec le sol. Elle est remplacée par le flux stationnaire de Darcy entre la nappe (pression nulle, profondeur z) et le milieu de la couche 3 (succion ψ₃ de van Genuchten), à la distance d : q = K (ψ₃ / d − 1), vers le haut quand ψ₃ > d, nul sinon (Gardner, 1958). L'eau remontée entre dans la couche 3 et sort de la nappe.

Géométrie : couches de 0,15, 0,30 et 0,50 m (bornes basses du champ pour Z2 et Z3), milieu de la couche 3 à 0,70 m ; limon silteux de van Genuchten (n = 1,5, capacité au champ 0,30, point de flétrissement 0,12) et conductivité à saturation de 0,05 m/j, ordre du till silteux.
"""
import pytest
import torch

from meandre.hydrotel.bv3c2 import vg_K, vg_psi, vg_through
from meandre.utils import settings
from meandre.vertical.water_table import WaterTable, capillary_rise

D = torch.float64
Z1, Z2, Z3 = 0.15, 0.30, 0.50
MIDDLE_3 = Z1 + Z2 + 0.5 * Z3
KS_M_PER_DAY = 0.05


def _soil(n):
    f = lambda x: torch.full((n,), float(x), dtype=D)
    thetas, n_vg = f(0.45), f(1.5)
    theta_r, alpha = vg_through(thetas, f(0.30), f(0.12), n_vg)
    return dict(thickness3=f(Z3), thetas3=thetas, theta_r3=theta_r, n3=n_vg, alpha3=alpha, ks3=f(KS_M_PER_DAY))


def _theta_at_suction(soil, psi):
    """Teneur en eau de la couche 3 à la succion psi (m) sur sa courbe de van Genuchten."""
    m = 1.0 - 1.0 / soil["n3"]
    return soil["theta_r3"] + (soil["thetas3"] - soil["theta_r3"]) * (1.0 + (soil["alpha3"] * psi).pow(soil["n3"])).pow(-m)


def test_default_keeps_the_root_extraction():
    assert settings.get("groundwater.capillary_rise") == "extraction"


def test_flux_decreases_with_depth_under_drought():
    soil = _soil(3)
    theta3 = _theta_at_suction(soil, torch.full((3,), 15.0, dtype=D))
    distance = torch.tensor([1.0, 3.0, 6.0], dtype=D) - MIDDLE_3
    q = capillary_rise(theta3, distance, rule="harmonic", **soil)
    assert torch.all(q > 0.0)
    assert q[0] > q[1] > q[2]
    # Darcy avec la conductivité d'interface harmonique de la courbe de la couche 3 entre le nœud (ψ₃) et la frange saturée.
    psi3 = vg_psi(theta3, soil["thetas3"], soil["n3"], soil["theta_r3"], soil["alpha3"])
    k3 = vg_K(theta3, soil["thetas3"], soil["ks3"], soil["n3"], soil["theta_r3"])
    k = 2.0 * k3 * soil["ks3"] / (k3 + soil["ks3"])
    assert torch.allclose(q, k * (psi3 / distance - 1.0), rtol=1e-12)


def test_no_rise_when_the_layer_is_wetter_than_equilibrium():
    soil = _soil(3)
    distance = torch.tensor([1.0, 3.0, 6.0], dtype=D) - MIDDLE_3
    wetter = _theta_at_suction(soil, 0.9 * distance)
    q = capillary_rise(wetter, distance, rule="harmonic", **soil)
    assert torch.all(q == 0.0)


@pytest.mark.parametrize("rule", ["max", "harmonic", "geometric", "suction_path"])
def test_rise_never_overshoots_equilibrium(rule):
    soil = _soil(4)
    theta3 = _theta_at_suction(soil, torch.full((4,), 40.0, dtype=D))
    # Nappe au-dessus du milieu de la couche (d < 0), au milieu, et à 1 et 3 m sous la surface.
    distance = torch.tensor([-0.2, 0.0, 1.0 - MIDDLE_3, 3.0 - MIDDLE_3], dtype=D)
    q = capillary_rise(theta3, distance, rule=rule, **soil)
    after = theta3 + q / soil["thickness3"]
    equilibrium = _theta_at_suction(soil, torch.clamp(distance, min=0.0))
    assert torch.all(q >= 0.0)
    assert torch.all(after <= equilibrium + 1e-12)
    assert torch.all(after <= soil["thetas3"] + 1e-12)
    # Nappe au milieu de la couche ou au-dessus : l'équilibre hydrostatique est la saturation, atteinte en un jour.
    assert torch.allclose(after[:2], soil["thetas3"][:2], rtol=1e-9)


def test_water_table_and_soil_balance_closes():
    """Une année de sécheresse : la transpiration vide la couche 3, la nappe la recharge par le bas ; nappe + sol + sorties constants à 1e-9 mm."""
    n = 3
    soil = _soil(n)
    fsa = torch.tensor([1.0, 0.9, 0.7], dtype=D)
    sy = torch.full((n,), 0.05, dtype=D)
    z_riv = torch.tensor([1.0, 3.0, 6.0], dtype=D)
    table = WaterTable(n_substep=4, exponent=2.0)
    theta3 = _theta_at_suction(soil, torch.full((n,), 5.0, dtype=D))
    s_gw = torch.zeros(n, dtype=D)
    z = z_riv.clone()
    start = s_gw + 1000.0 * fsa * soil["thickness3"] * theta3
    out = torch.zeros(n, dtype=D)
    risen = torch.zeros(n, dtype=D)
    for _ in range(365):
        # Transpiration de 2 mm/j bornée par l'eau au-dessus de la teneur résiduelle, en m par unité de surface de sol.
        e3 = torch.minimum(torch.full((n,), 2e-3, dtype=D), (theta3 - soil["theta_r3"] - 1e-3) * soil["thickness3"])
        theta3 = theta3 - e3 / soil["thickness3"]
        out = out + 1000.0 * fsa * e3
        q = capillary_rise(theta3, z - MIDDLE_3, rule="harmonic", **soil)
        theta3 = theta3 + q / soil["thickness3"]
        risen = risen + 1000.0 * fsa * q
        z, q_base, e_table = table(z, -q * fsa, sy, torch.full((n,), 1e-3, dtype=D), z_riv, torch.ones(n, dtype=D))
        out = out + 1000.0 * q_base
        s_gw = (z_riv - z) * sy * 1000.0
    end = s_gw + 1000.0 * fsa * soil["thickness3"] * theta3 + out
    assert torch.allclose(end, start, rtol=0.0, atol=1e-9)
    # La remontée est réelle et décroît avec la profondeur de la nappe.
    assert risen[0] > risen[1] > risen[2] > 0.0


def test_column_runs_with_the_rise_and_closes_its_water_table_balance(monkeypatch):
    """Colonne entière sur le cas fabriqué : l'extraction directe est éteinte, et la nappe perd exactement ce que la couche 3 gagne."""
    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case

    monkeypatch.setenv("MEANDRE_RETENTION", "van_genuchten")
    monkeypatch.setenv("MEANDRE_NAPPE_REMONTEE_CAPILLAIRE", "darcy")
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
    model.vertical_column.enable_free_water_table(e_frac=0.9, z_riv=3.0, z_ext=9.0)
    case = synthetic_case()
    case["forcing"][60:, :, 0] = 0.0
    column = model.vertical_column
    original_step, original_forward = column.column_step, column.forward
    days = []

    def forward_spy(*args, **kwargs):
        prod, a, diag = original_forward(*args, **kwargs)
        days.append({"theta3_soil": a.theta3.clone()})
        return prod, a, diag

    def step_spy(enriched, state, *args, **kwargs):
        out = original_step(enriched, state, *args, **kwargs)
        days[-1].update(s_old=state.S_gw.clone(), s_new=out.state.S_gw.clone(), theta3=out.state.theta3.clone(), recharge=out.recharge.clone(), baseflow=out.Q_baseflow.clone(), diag=out.diag)
        return out

    column.forward, column.column_step = forward_spy, step_spy
    try:
        with torch.no_grad():
            model.simulate(**case, return_diagnostics=True)
    finally:
        column.forward, column.column_step = original_forward, original_step
    soil = column._static["soil"]
    rises = torch.stack([d["diag"]["capillary_rise_mm"] for d in days])
    assert float(rises.sum()) > 0.0, "le banc ne produit aucune remontée"
    for d in days:
        assert torch.all(d["diag"]["etr_nappe"] == 0.0)
        rise = d["diag"]["capillary_rise_mm"]
        # Sol : la couche 3 gagne la remontée, rapportée à la surface du sol (simple précision : la différence des teneurs en eau tient à 1e-4 mm).
        torch.testing.assert_close((d["theta3"] - d["theta3_soil"]) * soil["z3"] * soil["fsa"] * 1000.0, rise, rtol=1e-4, atol=1e-4)
        # Nappe : le stock varie de la recharge nette (drainage moins remontée) moins le débit de base.
        torch.testing.assert_close(d["s_new"] - d["s_old"], d["recharge"] - d["baseflow"], rtol=1e-4, atol=1e-4)
