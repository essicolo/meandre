"""Départ à froid du sol à tranches saturé sous le lit de la rivière (column.cold_start_saturated_below_bed, 2026-12-01)."""
import torch

from meandre.utils import settings
from meandre.vertical.hydrotel_column import saturated_below_bed


def _profile():
    # Couche 1 de 0,15 m, sol profond de 9 m en six tranches de 1,5 m : tranches de 0,15-1,65, ..., 7,65-9,15 m sous la surface.
    z1, z2, z3 = torch.tensor([0.15]), torch.tensor([1.0]), torch.tensor([8.0])
    return z1, z2, z3, torch.full((1, 6), 0.36), torch.tensor([0.40])


def test_slices_below_bed_are_saturated_and_above_unchanged():
    z1, z2, z3, slices, thetas = _profile()
    out = saturated_below_bed(slices, z1, z2, z3, torch.tensor([4.65]), thetas)
    assert torch.allclose(out[0, :3], slices[0, :3])
    assert torch.allclose(out[0, 3:], thetas.expand(3))


def test_slice_crossed_by_bed_takes_its_saturated_share():
    z1, z2, z3, slices, thetas = _profile()
    out = saturated_below_bed(slices, z1, z2, z3, torch.tensor([4.0]), thetas)
    # Tranche 3,15-4,65 m : 0,65 m sous le lit sur 1,5 m.
    share = 0.65 / 1.5
    assert torch.allclose(out[0, 2], torch.tensor(0.36 * (1 - share) + 0.40 * share))


def test_bed_below_profile_changes_nothing():
    z1, z2, z3, slices, thetas = _profile()
    assert torch.allclose(saturated_below_bed(slices, z1, z2, z3, torch.tensor([20.0]), thetas), slices)


def test_setting_declared_off_by_default():
    assert settings.SCHEMA["column.cold_start_saturated_below_bed"].default is False
