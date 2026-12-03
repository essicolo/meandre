"""Chaque copie d'un sous-bassin reçoit son propre jeu de facteurs, dans l'ordre du domaine."""
import json

import pytest
import torch

from meandre.run.parameter_copies import node_multipliers, read_copies


def test_each_copy_gets_its_factors(tmp_path):
    path = tmp_path / "copies.json"
    path.write_text(json.dumps({"fields": ["K_c", "hillslope_factor"], "factors": [[1.0, 0.1], [0.9, 1.0], [1.1, 3.0]]}), encoding="utf-8")
    fields, factors = read_copies(str(path))
    m = node_multipliers(fields, factors, [2, 2, 2])
    assert torch.allclose(m["K_c"], torch.tensor([1.0, 1.0, 0.9, 0.9, 1.1, 1.1]))
    assert torch.allclose(m["hillslope_factor"], torch.tensor([0.1, 0.1, 1.0, 1.0, 3.0, 3.0]))


def test_a_mismatch_stops():
    with pytest.raises(ValueError):
        node_multipliers(["K_c"], [[1.0]], [2, 2])


def test_window_is_inclusive_of_both_dates():
    import pandas as pd
    from meandre.run.parameter_copies import window
    times = pd.date_range("2000-01-01", "2024-12-31")
    i, j = window(times, "2017-01-01", "2021-12-31")
    assert str(times[i])[:10] == "2017-01-01" and str(times[j - 1])[:10] == "2021-12-31"
