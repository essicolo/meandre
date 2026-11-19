"""Nappe de Dupuit-Boussinesq par tronçon (`groundwater.dupuit_boussinesq`), écrite le 2026-11-19.

Le débit de base d'un aquifère de versant de longueur L, de conductivité K et de charge moyenne h
au-dessus du lit vaut q = 2 K h² / L² par unité de surface. La loi uniforme de la recette,
k_b (h / h_ref)², en est le cas où K / L² est le même partout ; ici K vient du champ (K_aquifer) et
L du GRHQ.
"""
import polars as pl
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.utils import settings
from meandre.vertical.water_table import WaterTable


def test_water_table_gives_the_dupuit_flux():
    K, L, h = torch.tensor([5.0, 5.0]), torch.tensor([100.0, 400.0]), 1.5
    wt = WaterTable(n_substep=1, exponent=2.0)
    z_riv, sy = torch.full((2,), 5.0), torch.full((2,), 0.05)
    # Recharge égale au débit attendu : la charge ne bouge pas, le débit rendu est exactement 2 K h² / L².
    expected = 2.0 * K * h ** 2 / L ** 2
    _, q, _ = wt(z_riv - h, recharge=expected, sy=sy, k_b=2.0 * K / L ** 2, z_riv=z_riv, h_ref=torch.ones(2))
    assert torch.allclose(q, expected)
    assert torch.isclose(q[0] / q[1], torch.tensor(16.0))


def test_column_reads_lengths_and_field_conductivity(tmp_path):
    case = synthetic_case()
    coords = case["node_coords"]
    lengths = [100.0, 200.0, 300.0, 400.0, 500.0]
    pl.DataFrame({"lon": coords[:5, 0].numpy(), "lat": coords[:5, 1].numpy(), "longueur_versant_grhq_m": lengths}).write_parquet(tmp_path / "l.parquet")
    settings.override("groundwater.dupuit_boussinesq", True, force=True)
    settings.override("groundwater.hillslope_length_table", str(tmp_path / "l.parquet"), force=True)
    try:
        torch.manual_seed(0)
        model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, use_aquifer=True)
        model.vertical_column.enable_free_water_table()
        with torch.no_grad():
            flow = model.simulate(**case)[0]
            K = model.spatial_encoder(coords, case["territorial"].to_tensor()).K_aquifer
        expected_L = torch.tensor(lengths + [300.0])  # le sixième tronçon, absent de la table, prend la médiane
        assert torch.allclose(model.vertical_column._boussinesq_coeff, 2.0 * K / expected_L ** 2)
        assert bool(torch.isfinite(flow).all())
    finally:
        settings.override("groundwater.dupuit_boussinesq", False, force=True)
        settings.override("groundwater.hillslope_length_table", None, force=True)
