"""Profondeur minimale du profil au-dessus du roc (column.bedrock_depth_min_m, 2026-12-01)."""
import torch

from meandre.utils import settings
from meandre.vertical.hydrotel_column import bedrock_depth_with_floor, layers_to_bedrock


def test_floor_absent_leaves_depth_unchanged():
    depth = torch.tensor([0.0096, 0.29, 9.0])
    assert torch.equal(bedrock_depth_with_floor(depth, None), depth)


def test_floor_raises_only_shallow_reaches():
    depth = torch.tensor([0.0096, 0.29, 9.0])
    out = bedrock_depth_with_floor(depth, 0.5)
    assert torch.allclose(out, torch.tensor([0.5, 0.5, 9.0]))


def test_layers_sum_to_floored_depth():
    z1, z2, z3 = torch.tensor([0.1]), torch.tensor([0.4]), torch.tensor([1.0])
    a, b, c = layers_to_bedrock(z1, z2, z3, bedrock_depth_with_floor(torch.tensor([0.0096]), 0.5))
    assert torch.allclose(a + b + c, torch.tensor([0.5]))
    assert bool((c > 0).all())


def test_setting_declared_with_no_default():
    assert "column.bedrock_depth_min_m" in settings.SCHEMA
    assert settings.SCHEMA["column.bedrock_depth_min_m"].default is None
