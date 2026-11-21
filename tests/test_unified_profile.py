"""Profil unifié du sous-sol (2026-11-20) : une même physique pour les couches 2 et 3, et le roc tiré du SIGEOM.

Écoulement latéral de Dupuit sur la partie saturée d'une couche, q = f K_sat h (sin(pente) + 2 h / L) / L par unité
de surface du versant, h = z (θ − θ_fc) / (θ_s − θ_fc). Sur un versant plat il redonne la loi de Dupuit-Boussinesq,
2 K h² / L² ; sur un versant raide l'écoulement cinématique K h sin(pente) / L. Percolation vers le milieu du
dessous : Darcy sous gradient unitaire à la moyenne harmonique des deux conductivités, donc bornée par la moins
conductrice. Longueurs, pentes et conductivités sont celles du territoire (versants de 120 à 500 m, pentes de 1 à
10 %, sols de 0,1 à 1 m/j, roc cristallin fracturé à 0,09 m/j).
"""
import polars as pl
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.utils import settings
from meandre.vertical import soil_processes as sp


def _context(theta, slope_fraction, length_m, k_sat_m_per_day=0.5, thickness=0.8, porosity=0.45, theta_fc=0.30):
    return {"theta": torch.tensor([theta]), "theta_fc": torch.tensor([theta_fc]), "porosity": torch.tensor([porosity]),
            "thickness": torch.tensor([thickness]), "k_sat": torch.tensor([k_sat_m_per_day / 24.0]),
            "conductivity": torch.tensor([k_sat_m_per_day / 24.0]),
            "sin_slope": torch.sin(torch.atan(torch.tensor([slope_fraction]))),
            "hillslope_length_m": torch.tensor([length_m]), "hillslope_length_checked": True}


def test_dupuit_lateral_matches_boussinesq_on_flat_ground():
    process = sp.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 1.0})
    ctx = _context(theta=0.375, slope_fraction=0.0, length_m=240.0)
    h = 0.8 * (0.375 - 0.30) / (0.45 - 0.30)
    expected = 2.0 * (0.5 / 24.0) * h ** 2 / 240.0 ** 2
    assert torch.allclose(process.flux(ctx), torch.tensor([expected]), rtol=1e-5)


def test_dupuit_lateral_is_kinematic_on_a_steep_hillslope():
    process = sp.SoilProcess(layer=2, kind="lateral", form="BASE_DUPUIT", params={"factor": 10.0})
    ctx = _context(theta=0.33, slope_fraction=0.10, length_m=240.0)
    h = 0.8 * (0.33 - 0.30) / (0.45 - 0.30)
    sin_slope = float(ctx["sin_slope"])
    kinematic = 10.0 * (0.5 / 24.0) * h * sin_slope / 240.0
    q = float(process.flux(ctx))
    # Le terme de nappe 2 h / L vaut ici 1,3 % du terme de pente.
    assert kinematic < q < 1.02 * kinematic


def test_dupuit_lateral_stops_at_field_capacity_and_drains_as_boussinesq():
    process = sp.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 1.0})
    assert float(process.flux(_context(theta=0.29, slope_fraction=0.05, length_m=240.0))) == 0.0
    # Décrue sans recharge sur terrain plat : dh/dt = −a h², donc 1/h croît linéairement, de pente a = 2 K / (Sy L²).
    drainable, thickness, K, L = 0.15, 0.8, 0.5 / 24.0, 120.0
    theta = torch.tensor([0.45])
    heights = []
    for _ in range(24 * 60):
        ctx = _context(theta=float(theta), slope_fraction=0.0, length_m=L)
        theta = theta - process.flux(ctx) / thickness
        heights.append(thickness * (float(theta) - 0.30) / drainable)
    inverse = [1.0 / heights[24 * d - 1] for d in (10, 30, 60)]
    slope_per_hour = 2.0 * K / (drainable * L ** 2)
    assert inverse[1] - inverse[0] == pytest.approx(slope_per_hour * 24 * 20, rel=0.02)
    assert inverse[2] - inverse[1] == pytest.approx(slope_per_hour * 24 * 30, rel=0.02)


def test_interface_percolation_is_bounded_by_the_less_conductive_medium():
    process = sp.SoilProcess(layer=3, kind="percolation", form="PERC_INTERFACE", params={"k_below": torch.tensor([0.0864 / 24.0])})
    wet = _context(theta=0.45, slope_fraction=0.05, length_m=240.0)
    q_wet = float(process.flux(wet))
    k_soil, k_rock = 0.5 / 24.0, 0.0864 / 24.0
    assert q_wet == pytest.approx(2.0 * k_soil * k_rock / (k_soil + k_rock), rel=1e-5)
    assert q_wet < k_rock * 2.0 and q_wet < k_soil
    dry = dict(wet, conductivity=torch.tensor([1e-9]))
    assert float(process.flux(dry)) < 2.1e-9


def test_column_takes_rock_storage_and_conductivity_from_the_table(tmp_path):
    case = synthetic_case()
    coords = case["node_coords"]
    k_rock = [0.0864, 0.0864, 0.019, 0.019, 8.64e-4]
    porosity = [0.01, 0.01, 0.02, 0.02, 0.05]
    pl.DataFrame({"lon": coords[:5, 0].numpy(), "lat": coords[:5, 1].numpy(), "longueur_versant_grhq_m": [100.0, 200.0, 300.0, 400.0, 500.0]}).write_parquet(tmp_path / "l.parquet")
    pl.DataFrame({"lon": coords[:5, 0].numpy(), "lat": coords[:5, 1].numpy(), "k_rock_m_per_day": k_rock, "drainable_porosity": porosity}).write_parquet(tmp_path / "roc.parquet")
    settings.override("groundwater.dupuit_boussinesq", True, force=True)
    settings.override("groundwater.hillslope_length_table", str(tmp_path / "l.parquet"), force=True)
    settings.override("groundwater.rock_table", str(tmp_path / "roc.parquet"), force=True)
    try:
        torch.manual_seed(0)
        model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
        model.vertical_column.enable_free_water_table()
        with torch.no_grad():
            flow = model.simulate(**case)[0]
        column = model.vertical_column
        lengths = torch.tensor([100.0, 200.0, 300.0, 400.0, 500.0, 300.0])
        # Le sixième tronçon, absent des tables, prend leur médiane.
        expected_k = torch.tensor(k_rock + [0.019])
        # Conductivité latérale du roc : celle de la matrice multipliée par le facteur de versant du champ.
        with torch.no_grad():
            factor = model.spatial_encoder(coords, case["territorial"].to_tensor()).hillslope_factor
        assert bool((factor >= 1.0).all())
        assert torch.allclose(column._boussinesq_coeff, 2.0 * expected_k * factor / lengths ** 2)
        # La porosité de drainage du réservoir reste celle de la recette, uniforme (R598) : la table ne donne que la conductivité.
        assert column._rock_porosity is None
        assert bool(torch.isfinite(flow).all())
    finally:
        settings.override("groundwater.dupuit_boussinesq", False, force=True)
        settings.override("groundwater.hillslope_length_table", None, force=True)
        settings.override("groundwater.rock_table", None, force=True)


def test_van_genuchten_gradients_are_finite_at_saturation_and_when_dry():
    # Une couche qui sature (theta = theta_s exactement, cas courant de la couche 3 sous le plafond du substratum) ou
    # qui sèche jusqu'à sa teneur résiduelle ne doit pas rendre de gradient infini ou indéfini : un seul tronçon dans
    # ce cas jette le bloc entier à l'entraînement (2026-11-20, tous les blocs jetés pendant une époque).
    from meandre.hydrotel.bv3c2 import vg_K, vg_psi
    thetas, theta_r, alpha = torch.tensor([0.45, 0.45, 0.45]), torch.tensor([0.05, 0.05, 0.05]), torch.tensor([1.5, 1.5, 1.5])
    for n_value in (1.2, 1.5, 2.5):
        theta = torch.tensor([0.45, 0.05, 0.30], requires_grad=True)
        ks = torch.tensor([0.02, 0.02, 0.02], requires_grad=True)
        n = torch.full((3,), n_value, requires_grad=True)
        k = vg_K(theta, thetas, ks, n, theta_r)
        psi = vg_psi(theta, thetas, n, theta_r, alpha)
        grads = torch.autograd.grad((k + psi).sum(), (theta, ks, n))
        for g in grads:
            assert bool(torch.isfinite(g).all()), (n_value, g)
        assert bool(torch.isfinite(k).all()) and bool(torch.isfinite(psi).all())
    # À saturation la conductivité vaut K_sat et la succion est nulle, aux arrondis près.
    assert float(vg_K(torch.tensor([0.45]), thetas[:1], torch.tensor([0.02]), torch.tensor([1.5]), theta_r[:1])) == pytest.approx(0.02, rel=5e-2)
