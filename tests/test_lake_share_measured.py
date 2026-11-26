"""Part mesurée de l'écoulement local qui traverse les lacs hors réseau (`lakes.share_table`), écrit le 2026-11-25.

Motif : la part rd = 1 − exp(−c f) reposait sur un coefficient c = 6,7 fixé. Mesurée sur la topographie (chemins d'écoulement jusqu'à la première eau libre hors réseau), elle vaut 0,31 en moyenne sur 24 406 tronçons de rivière contre 0,23 pour la formule, avec des écarts de 0,26 à 0,62 entre quartiles à fraction d'eau égale.
"""
import numpy as np
import pandas as pd
import torch

from meandre.model import HydroModel, lake_share_at
from meandre.utils import settings


def test_default_keeps_the_formula():
    assert settings.get("lakes.share_table") is None


def test_table_is_matched_by_coordinates(tmp_path):
    pd.DataFrame({"lon": [-72.5, -71.0], "lat": [46.1, 47.2], "lake_drained_fraction": [0.4, 0.05]}).to_parquet(tmp_path / "p.parquet")
    got = lake_share_at(torch.tensor([[-71.0, 47.2], [-72.5, 46.1], [-60.0, 50.0]]), str(tmp_path / "p.parquet"))
    assert got.tolist() == [0.05000000074505806, 0.4000000059604645, 0.0]


def test_measured_share_replaces_the_formula():
    model = HydroModel(n_nodes=3, n_forcing=6, use_temperature=False)
    f = torch.tensor([0.0, 0.05, 0.2])
    model.set_distributed_lakes(f, 6.7, 171.0, 1.0, 0.5, {"c": (0.5, 50.0), "T": (20.0, 2000.0)})
    formula = model.distributed_lakes_values()["share"]
    assert torch.allclose(formula, 1.0 - torch.exp(-6.7 * f), rtol=1e-4)
    model.set_lake_share(torch.tensor([0.1, 0.3, 0.6]))
    assert torch.allclose(model.distributed_lakes_values()["share"], torch.tensor([0.1, 0.3, 0.6]))
