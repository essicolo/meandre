"""Sorties du champ spatial imposées par tronçon depuis une table (`spatial.imposed_fields`), écrit le 2026-11-23.

Le débit n'identifie pas la carte de fonte (registre R634) : calée à part sur le calendrier de la grille NEISIM, elle entre dans le modèle comme une contrainte, pas comme un terme de perte. La table porte une valeur par tronçon ; où elle n'en porte pas, la sortie du champ reste la sienne.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from meandre.run.imposed_fields import read_imposed_fields
from meandre.spatial.field_network import SpatialFieldNetwork, SpatialParams
from meandre.utils.settings import SCHEMA

TERRITORIES = [("abit", np.array([1, 2, 3]), 0, 3), ("mont", np.array([1, 2]), 3, 2)]


def _sp(value):
    names = [f.name for f in SpatialParams.__dataclass_fields__.values()]
    return SpatialParams.from_tensor(torch.full((5, len(names)), float(value)))


def _table(tmp_path, rows):
    path = tmp_path / "carte.parquet"
    pd.DataFrame(rows, columns=["region", "troncon", "C_f", "T_melt"]).to_parquet(path, index=False)
    return str(path)


def test_table_is_aligned_on_territory_and_reach(tmp_path):
    """Les lignes arrivent dans le désordre ; l'ordre rendu est celui des tronçons du domaine."""
    path = _table(tmp_path, [("mont", 2, 5.0, 0.5), ("abit", 1, 1.0, -1.0), ("mont", 1, 4.0, 0.0), ("abit", 3, 3.0, 1.0), ("abit", 2, 2.0, -0.5)])
    values = read_imposed_fields(path, TERRITORIES)
    assert values["C_f"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert values["T_melt"].tolist() == [-1.0, -0.5, 1.0, 0.0, 0.5]


def test_reach_absent_from_the_table_is_left_to_the_field(tmp_path):
    values = read_imposed_fields(_table(tmp_path, [("abit", 1, 1.0, -1.0), ("mont", 2, 5.0, np.nan)]), TERRITORIES)
    assert np.isnan(values["C_f"]).tolist() == [False, True, True, True, False]
    assert np.isnan(values["T_melt"]).tolist() == [False, True, True, True, True]


def test_duplicated_reach_is_refused(tmp_path):
    with pytest.raises(ValueError):
        read_imposed_fields(_table(tmp_path, [("abit", 1, 1.0, 0.0), ("abit", 1, 2.0, 0.0)]), TERRITORIES)


def test_imposed_value_replaces_the_field_where_given_only():
    net = SpatialFieldNetwork.__new__(SpatialFieldNetwork)
    torch.nn.Module.__init__(net)
    value = torch.tensor([1.0, 2.0, 0.0, 0.0, 5.0])
    given = torch.tensor([True, True, False, False, True])
    net.imposed_values = {"C_f": (value, given)}
    out = net._apply_multipliers(_sp(0.7))
    assert torch.allclose(out.C_f, torch.tensor([1.0, 2.0, 0.7, 0.7, 5.0]))
    assert torch.allclose(out.T_melt, torch.full((5,), 0.7))


def test_imposed_value_carries_no_gradient_to_the_field():
    """Contrainte et non terme de perte : là où la valeur est imposée, rien ne remonte vers le réseau."""
    net = SpatialFieldNetwork.__new__(SpatialFieldNetwork)
    torch.nn.Module.__init__(net)
    net.imposed_values = {"C_f": (torch.full((5,), 2.0), torch.tensor([True, True, True, False, False]))}
    raw = torch.full((5, len(SpatialParams.__dataclass_fields__)), 0.7, requires_grad=True)
    out = net._apply_multipliers(SpatialParams.from_tensor(raw))
    out.C_f.sum().backward()
    column = [f.name for f in SpatialParams.__dataclass_fields__.values()].index("C_f")
    assert raw.grad[:, column].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]


def test_unknown_field_is_refused():
    net = SpatialFieldNetwork.__new__(SpatialFieldNetwork)
    torch.nn.Module.__init__(net)
    net.imposed_values = {"facteur_inconnu": (torch.ones(5), torch.ones(5, dtype=torch.bool))}
    with pytest.raises(AttributeError):
        net._apply_multipliers(_sp(0.7))


def test_setting_is_declared_and_off_by_default():
    assert SCHEMA["spatial.imposed_fields"].default is None
