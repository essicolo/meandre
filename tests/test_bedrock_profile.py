"""Banc du profil jusqu'au roc (`column.bedrock_depth_table`), écrit le 2026-11-27.

Motif : la nappe était un réservoir à part, de porosité de drainage 0,05 uniforme, sans base ni géométrie, superposé au sol et dont le stock pouvait devenir négatif. Posée, la table fait descendre la couche 3 jusqu'au roc : la nappe devient la zone saturée de la couche 3 à l'équilibre hydrostatique, et son écoulement latéral de Dupuit le débit de base. Absente, rien ne change.
"""
import pandas as pd
import torch

from meandre.utils import settings
from meandre.vertical.hydrotel_column import _BEDROCK_CACHE, bedrock_depth_at, layers_to_bedrock


def test_default_keeps_the_learned_thickness():
    assert settings.get("column.bedrock_depth_table") is None


def test_deep_bedrock_extends_layer_three_only():
    z1, z2, z3 = torch.tensor([0.15, 0.10]), torch.tensor([0.80, 1.20]), torch.tensor([2.0, 3.0])
    a, b, c = layers_to_bedrock(z1, z2, z3, torch.tensor([20.0, 4.3]))
    assert torch.equal(a, z1) and torch.equal(b, z2)
    assert torch.allclose(c, torch.tensor([20.0 - 0.95, 4.3 - 1.30]))
    assert torch.allclose(a + b + c, torch.tensor([20.0, 4.3]))


def test_shallow_bedrock_scales_the_three_layers():
    z1, z2, z3 = torch.tensor([0.15]), torch.tensor([0.80]), torch.tensor([2.0])
    a, b, c = layers_to_bedrock(z1, z2, z3, torch.tensor([0.59]))
    scale = 0.59 / 2.95
    assert torch.allclose(torch.cat([a, b, c]), torch.tensor([0.15, 0.80, 2.0]) * scale)
    assert torch.all(c > 0)


def test_both_rules_meet_at_the_learned_total():
    z1, z2, z3 = torch.tensor([0.15]), torch.tensor([0.80]), torch.tensor([2.0])
    total = (z1 + z2 + z3).item()
    below = torch.cat(layers_to_bedrock(z1, z2, z3, torch.tensor([total * (1 - 1e-6)])))
    above = torch.cat(layers_to_bedrock(z1, z2, z3, torch.tensor([total * (1 + 1e-6)])))
    assert torch.allclose(below, above, atol=1e-5)


def test_gradient_reaches_the_learned_thicknesses():
    z2 = torch.tensor([0.80, 0.80], requires_grad=True)
    z3 = torch.tensor([2.0, 2.0], requires_grad=True)
    a, b, c = layers_to_bedrock(torch.tensor([0.15, 0.15]), z2, z3, torch.tensor([10.0, 1.0]))
    (a + b + c).sum().backward()
    assert torch.isfinite(z2.grad).all() and torch.isfinite(z3.grad).all()


def test_table_is_matched_on_coordinates_and_missing_reaches_take_the_median(tmp_path, monkeypatch):
    path = tmp_path / "roc.parquet"
    pd.DataFrame({"lon": [-71.2662, -70.7951, -72.5], "lat": [46.7669, 47.1295, 45.1], "depth_to_bedrock_m": [12.0, 3.0, 8.0]}).to_parquet(path)
    real_get = settings.get
    monkeypatch.setattr(settings, "get", lambda key, *a, **k: str(path) if key == "column.bedrock_depth_table" else real_get(key))
    _BEDROCK_CACHE.clear()
    depth = bedrock_depth_at(torch.tensor([[-71.2662, 46.7669], [-60.0, 50.0], [-70.7951, 47.1295]], dtype=torch.float64))
    assert torch.allclose(depth, torch.tensor([12.0, 8.0, 3.0]))


def test_depth_factor_output_is_centred_on_the_map():
    from meandre.spatial.field_network import FIELD_BOUNDS, SpatialParams, _log_center
    assert "bedrock_depth_factor" in SpatialParams.__dataclass_fields__
    lo, hi, scale = FIELD_BOUNDS["bedrock_depth_factor"]
    assert (lo, hi, scale) == (0.25, 4.0, "log10")
    assert _log_center("bedrock_depth_factor") == 1.0
