"""Banc de l'impédance de la glace (`column.frozen_conductivity = "ice_impedance"`), écrit le 2026-11-25.

Motif : le sol gelé était traité par des portes sans mécanisme, un seuil de 10 mm de neige au-dessus duquel le gel ne compte plus, une amplitude, et un facteur 0,5 sur le drainage profond dès que le sol gèle. Loi physique : la glace des pores réduit la conductivité, K_gelé = K · 10^(−Ω F_glace), F_glace la part de la porosité occupée par la glace (Hansson et al. 2004 ; Swenson et al. 2012, CLM, Ω = 6). Un sol gelé sec reste perméable, un sol gelé humide ne l'est presque plus, et la neige n'agit que par la profondeur de gel qu'elle permet.
"""
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.utils import settings

D = torch.float64
ENV = "MEANDRE_GEL_CONDUCTIVITE"


def _day(monkeypatch, law, theta1, frost_cm, swe_mm=0.0, rain=20.0):
    if law is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, law)
    n = theta1.shape[0]
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).expand(n).clone()
    f = lambda x: torch.full((n,), float(x), dtype=D)
    m = bv.BV3C2Clone(n_substep=64, frozen_gate_continuous=True)
    m.semi_implicite = True
    return m(theta1, f(0.30), f(0.30), f(rain), f(0.5), f(frost_cm), f(swe_mm), p)


def test_defaults_keep_the_gate():
    assert settings.get("column.frozen_conductivity") == "gate"
    assert settings.get("column.ice_impedance_omega") == 6.0


def test_unfrozen_soil_is_unchanged(monkeypatch):
    theta1 = torch.tensor([0.20, 0.35], dtype=D)
    ref = _day(monkeypatch, None, theta1, 0.0)
    got = _day(monkeypatch, "ice_impedance", theta1, 0.0)
    for a, b in zip(ref[:4], got[:4]):
        assert torch.equal(a, b)


def test_wet_frozen_soil_runs_off_and_dry_frozen_soil_infiltrates(monkeypatch):
    ths = float(bv.make_params("silt_loam", "silt_loam", "silt_loam")["thetas1"])
    theta1 = torch.tensor([0.25 * ths, 0.90 * ths], dtype=D)
    frozen = _day(monkeypatch, "ice_impedance", theta1, 30.0)
    thawed = _day(monkeypatch, "ice_impedance", theta1, 0.0)
    surface_frozen, surface_thawed = frozen[0], thawed[0]
    # Le sol gelé humide ruisselle bien plus que le même sol dégelé ; le sol gelé sec reste perméable.
    assert surface_frozen[1] > 2.0 * surface_thawed[1]
    assert surface_frozen[0] < surface_frozen[1]


def test_snow_acts_only_through_the_frost_depth(monkeypatch):
    theta1 = torch.tensor([0.30, 0.40], dtype=D)
    light = _day(monkeypatch, "ice_impedance", theta1, 20.0, swe_mm=0.0)
    deep = _day(monkeypatch, "ice_impedance", theta1, 20.0, swe_mm=200.0)
    for a, b in zip(light[:4], deep[:4]):
        assert torch.equal(a, b)
