"""Correction par la viscosité (R384) : les vidanges à constante de temps suivent le facteur, BASE_LINEAR non."""
import torch

from meandre.vertical.soil_processes import SoilProcess


def _ctx(visc=None):
    c = {"theta": torch.tensor([0.45]), "theta_fc": torch.tensor([0.30]), "thickness": torch.tensor([1.0]),
         "conductivity": torch.tensor([0.01]), "sin_slope": torch.tensor([0.05]), "porosity": torch.tensor([0.50])}
    if visc is not None:
        c["visc"] = torch.tensor([visc])
    return c


def test_time_constant_drainage_follows_viscosity():
    p = SoilProcess(layer=3, kind="percolation", form="PERC_THRESH_POWER", params={"tau": 48.0})
    without = p.flux(_ctx())
    avec = p.flux(_ctx(0.6))
    assert torch.allclose(avec, 0.6 * without)


def test_base_linear_does_not_double_the_correction():
    p = SoilProcess(layer=2, kind="lateral", form="BASE_LINEAR")
    assert torch.allclose(p.flux(_ctx(0.6)), p.flux(_ctx()))


def test_saturated_hillslope_uses_temperature_corrected_ks_once():
    process = SoilProcess(layer=3, kind="lateral", form="BASE_HILLSLOPE_SATURATED", params={"factor": 100})
    warm = _ctx() | {"k_sat": torch.tensor([0.01]), "hillslope_length_m": torch.tensor([1200.])}
    cold = warm | {"k_sat": 0.6 * warm["k_sat"], "visc": torch.tensor([0.6])}
    torch.testing.assert_close(process.flux(cold), 0.6 * process.flux(warm))
