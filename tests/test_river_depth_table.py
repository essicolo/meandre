"""Banc de la profondeur du lit par tronçon (`groundwater.river_depth_table`), écrit le 2026-11-27.

Motif : la nappe libre plaçait le lit de tous les cours d'eau à 5 m sous la surface, alors que l'encaissement du drainage va de moins de 2 m en plaine à plus de 25 m en vallée (hauteur au-dessus du drainage, Nobre et al. 2011). Absente, la table laisse la valeur uniforme ; présente, chaque tronçon reçoit la sienne, et un tronçon absent garde la valeur uniforme.
"""
from types import SimpleNamespace

import pandas as pd
import torch

from meandre.model import river_depth_at
from meandre.utils import settings
from meandre.vertical.hydrotel_column import HydrotelColumn


def test_default_is_the_uniform_depth():
    assert settings.get("groundwater.river_depth_table") is None
    column = SimpleNamespace(_water_table={"z_riv": 5.0}, _river_depth=None)
    like = torch.zeros(4)
    bed = HydrotelColumn._bed_depth(column, like)
    assert torch.equal(bed, torch.full_like(like, 5.0))


def test_per_reach_depth_is_used_in_the_dtype_of_the_state():
    column = SimpleNamespace(_water_table={"z_riv": 5.0}, _river_depth=torch.tensor([1.5, 8.0, 25.0]))
    like = torch.zeros(3, dtype=torch.float64)
    bed = HydrotelColumn._bed_depth(column, like)
    assert bed.dtype == torch.float64
    assert torch.equal(bed, torch.tensor([1.5, 8.0, 25.0], dtype=torch.float64))


def test_table_is_matched_on_coordinates_and_missing_reaches_keep_the_default(tmp_path):
    path = tmp_path / "lit.parquet"
    pd.DataFrame({"lon": [-71.26616668, -70.795128], "lat": [46.76689148, 47.1295013], "river_depth_m": [9.5, 3.25]}).to_parquet(path)
    coords = torch.tensor([[-71.26616668, 46.76689148], [-72.0, 45.0], [-70.795128, 47.1295013]], dtype=torch.float32)
    depth, known = river_depth_at(coords, path, 5.0)
    assert known == 2
    assert torch.allclose(depth, torch.tensor([9.5, 5.0, 3.25]))


def test_bed_depth_moves_the_water_table_depth_not_the_head():
    """Le stock de nappe fixe la charge au-dessus du lit (S / 1000 Sy) ; changer le lit déplace la profondeur de la nappe sous la surface du même écart, donc ce que lisent la remontée capillaire et l'extraction, sans changer le débit de base."""
    storage_mm, sy = torch.tensor([50.0, 50.0]), 0.05
    head = storage_mm / (1000.0 * sy)
    for bed in (torch.tensor([5.0, 5.0]), torch.tensor([2.0, 20.0])):
        column = SimpleNamespace(_water_table={"z_riv": 5.0}, _river_depth=bed)
        depth = HydrotelColumn._bed_depth(column, storage_mm) - head
        assert torch.allclose(HydrotelColumn._bed_depth(column, storage_mm) - depth, head)
        assert torch.allclose(depth, bed - head)
