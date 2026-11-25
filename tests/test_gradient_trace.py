"""Banc de la trace du gradient le long de la colonne d'un tronçon (`probe.gradient_trace`), écrit le 2026-11-25."""
import numpy as np
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case


@pytest.mark.parametrize("segments", ["0", "5"])
def test_trace_keeps_one_value_per_day_and_the_gradient(tmp_path, monkeypatch, segments):
    out = tmp_path / "trace.npz"
    monkeypatch.setenv("MEANDRE_SONDE_TRACE", f"2:{out}")
    monkeypatch.setenv("MEANDRE_SEGMENT_GRADIENT", segments)
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    case = synthetic_case(n_days=60)
    q, _ = model.simulate(**case)
    q[:, 5].sum().backward()
    model.vertical_column.gradient_trace.save()
    z = np.load(out)
    assert len(z["day_index"]) == 60 and list(z["day_doy"][:3]) == [1, 2, 3]
    assert len(z["val_prod"]) == 60 and len(z["val_theta1"]) == 60
    assert z["gabs_prod"].sum() > 0
