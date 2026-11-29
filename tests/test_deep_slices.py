"""Banc du sol à N tranches (`column.deep_slices`), écrit le 2026-11-29.

Valeurs du tronçon 2390 du Saint-Laurent sud-ouest (champ de l'époque 1 du profil jusqu'au roc à base fermée) : Z2 0,81748 m, Z3 1,15407 m, porosité 0,58277, capacité au champ 0,44299, point de flétrissement 0,18996, n de van Genuchten 1,38432, K_sat 0,62126 m/j, facteur de versant 6,32, versant de 241 m. En février 2007, ce tronçon saturé et gelé, sans apport, multipliait le gradient par deux à trois chaque jour sous la table hydrostatique (registre R690).
"""
import math

import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre.utils import settings
from meandre.vertical import soil_processes as sp

D = torch.float64
LAWS = ("van_genuchten_ippisch", "gardner_kirchhoff")


def f(x, n=1):
    return torch.full((n,), float(x), dtype=D)


@pytest.fixture(autouse=True)
def _recipe(monkeypatch):
    monkeypatch.setenv("MEANDRE_K_ENTRE_COUCHES", "harmonic")
    monkeypatch.delenv("MEANDRE_VSA_B", raising=False)


def params(factor=6.32108, slope=0.05, ks3=0.62126, alpha_scale=1.0):
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=slope, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).clone()
    v = dict(porosity_1=0.60456, porosity_3=0.58277, theta_fc_1=0.44889, theta_fc_3=0.44299, theta_wp_1=0.18678, theta_wp_3=0.18996)
    n = f(1.38432)
    p.update(thetas1=f(v["porosity_1"]), thetas3=f(v["porosity_3"]), ks1=f(0.4286 / 24), z2=f(0.81748), z3=f(1.15407))
    for i in (1, 3):
        thr, alpha = bv.vg_through(f(v[f"porosity_{i}"]), f(v[f"theta_fc_{i}"]), f(v[f"theta_wp_{i}"]), n)
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = n, thr, alpha
    p["vg_alpha3"] = p["vg_alpha3"] * alpha_scale
    p["ks3"] = ks3 if torch.is_tensor(ks3) else f(ks3 / 24)
    p["hillslope_length_m"] = f(241.0)
    p["soil_profile"] = sp.SoilProfile(processes=(sp.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": factor}),))
    return p


def day(model, p, t1, s, apport=0.0, etp=0.0, e1=0.0, es=None, frost=0.0, swe=0.0):
    es = torch.zeros_like(s) if es is None else es
    return model(t1, s, f(apport), f(etp), f(frost), f(swe), p, f(e1), es)


def water_mm(p, t1, s):
    dz = (p["z2"] + p["z3"]) / s.shape[1]
    return float((p["z1"] * t1 + (s * dz[:, None]).sum(1)).sum()) * 1000.0


def test_default_is_the_clone():
    assert settings.get("column.deep_slices") == 0
    assert settings.get("column.slice_retention") == "gardner_kirchhoff"


def test_slices_conserve_the_water_of_the_layers():
    z2, z3 = f(0.81748), f(1.15407)
    s = ds.slices_from_layers(f(0.45), f(0.52), z2, z3, 5)
    t2, t3 = ds.layers_from_slices(s, z2, z3)
    # La tranche a cheval sur l'ancienne limite melange les deux couches : seule l'eau totale se conserve.
    assert abs(float(t2 * z2 + t3 * z3) - float(0.45 * z2 + 0.52 * z3)) < 1e-12
    u2, u3 = ds.layers_from_slices(ds.slices_from_layers(f(0.5), f(0.5), z2, z3, 5), z2, z3)
    assert abs(float(u2) - 0.5) < 1e-12 and abs(float(u3) - 0.5) < 1e-12
    dz = (z2 + z3) / 5
    assert abs(float((s * dz).sum()) - float(0.45 * z2 + 0.52 * z3)) < 1e-12


@pytest.mark.parametrize("law", LAWS)
def test_column_at_rest_reaches_hydrostatic_equilibrium(monkeypatch, law):
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", law)
    p = params(factor=0.0)
    m = ds.DeepSliceSoil(6, 64)
    t1, s = f(0.40), torch.full((1, 6), 0.45, dtype=D)
    w0 = water_mm(p, t1, s)
    for _ in range(400):
        *_, t1, s, _ = day(m, p, t1, s)
    law_ = ds.SliceLaw(law, p["thetas3"], p["theta_r3"], p["vg_alpha3"], p["vg_n3"], p["ks3"], settings.get("column.slice_air_entry_m"), settings.get("column.slice_specific_storage_per_m"))
    psi = law_.psi(s)[0]
    dz = float((p["z2"] + p["z3"]) / 6)
    # Succion qui croit d'une epaisseur de tranche vers le haut, a 2 % pres de dz.
    steps = (psi[:-1] - psi[1:]).tolist()
    assert all(abs(x - dz) < 0.02 * dz for x in steps), steps
    assert abs(water_mm(p, t1, s) - w0) < 1e-6


@pytest.mark.parametrize("law", LAWS)
def test_saturated_column_drains_with_a_contracting_derivative(monkeypatch, law):
    """Le defaut de R690 : colonne saturee et gelee, sans apport. Ici la derivee d'un jour au suivant reste entre 0 et 1."""
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", law)
    p = params()
    m = ds.DeepSliceSoil(4, 64, frozen_gate_continuous=True)
    t1, s = f(0.585), torch.full((1, 4), 0.58277, dtype=D)
    totals = []
    for _ in range(15):
        s_in = s.clone().requires_grad_(True)
        t1_in = t1.clone().requires_grad_(True)
        *_, t1n, sn, _ = day(m, p, t1_in, s_in, frost=48.0, swe=110.0)
        total = (sn.sum() * float((p["z2"] + p["z3"]) / 4) + t1n.sum() * float(p["z1"]))
        g_s, g_1 = torch.autograd.grad(total, (s_in, t1_in))
        for g in g_s.reshape(-1).tolist() + g_1.reshape(-1).tolist():
            assert -1e-9 <= g <= 1.0 + 1e-9, (g_s, g_1)
        t1, s = t1n.detach(), sn.detach()
        totals.append(water_mm(p, t1, s))
    assert all(b <= a + 1e-9 for a, b in zip(totals, totals[1:])), totals


@pytest.mark.parametrize("law", [pytest.param("van_genuchten_ippisch", marks=pytest.mark.xfail(strict=True, reason="n = 1,38 : conductivite trop raide pres de la saturation, jacobienne d'un jour jusqu'a 158 en norme 1 (banc du 2026-11-29)")), "gardner_kirchhoff"])
def test_each_slice_derivative_is_bounded(monkeypatch, law):
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", law)
    p = params()
    m = ds.DeepSliceSoil(4, 64)
    t1, s = f(0.585), torch.full((1, 4), 0.58277, dtype=D)
    for _ in range(10):
        s_in = s.clone().requires_grad_(True)
        *_, t1n, sn, _ = day(m, p, t1, s_in)
        J = torch.stack([torch.autograd.grad(sn[0, i], s_in, retain_graph=True)[0][0] for i in range(4)])
        # Norme 1 de la jacobienne d'un jour : l'eau d'une tranche ne peut pas en produire davantage ailleurs.
        assert float(J.abs().sum(0).max()) <= 1.0 + 1e-6, J
        t1, s = t1n.detach(), sn.detach()


def test_flat_saturated_column_starts_at_the_boussinesq_rate(monkeypatch):
    monkeypatch.setattr(ds, "DT_H", 0.024)
    p = params(slope=0.0)
    m = ds.DeepSliceSoil(4, 4)
    t1, s = f(0.60456), torch.full((1, 4), 0.58277, dtype=D)
    _, hyp, *_ = day(m, p, t1, s)
    H = float(p["z2"] + p["z3"])
    rate = 2.0 * 6.32108 * float(p["ks3"]) * H * H / 241.0 ** 2
    assert abs(float(hyp) / 1000.0 - rate * 0.024) < 0.01 * rate * 0.024


@pytest.mark.parametrize("law", LAWS)
def test_water_balance_closes(monkeypatch, law):
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", law)
    p = params()
    m = ds.DeepSliceSoil(5, 64)
    t1, s = f(0.40), torch.linspace(0.40, 0.55, 5, dtype=D)[None, :]
    w0 = water_mm(p, t1, s)
    out_mm = 0.0
    rain = [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0]
    for r in rain:
        es = torch.full((1, 5), 0.3, dtype=D)
        ps_, ph, pb, rech, t1, s, _ = day(m, p, t1, s, apport=r, etp=3.0, e1=1.0, es=es)
        out_mm += float(ps_ + ph + pb) + 1.0 + 1.5
    assert abs(w0 + sum(rain) - out_mm - water_mm(p, t1, s)) < 1e-6


@pytest.mark.parametrize("law", LAWS)
def test_gradient_reaches_conductivity_hillslope_factor_and_alpha(monkeypatch, law):
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", law)
    ks3 = f(0.62126 / 24).requires_grad_(True)
    fac = torch.tensor(6.32108, dtype=D, requires_grad=True)
    a_scale = torch.tensor(1.0, dtype=D, requires_grad=True)
    p = params(factor=fac, ks3=ks3, alpha_scale=a_scale)
    m = ds.DeepSliceSoil(4, 32)
    t1, s = f(0.45), torch.full((1, 4), 0.55, dtype=D)
    hyp_total = 0.0
    for r in (10.0, 0.0, 0.0):
        _, hyp, _, _, t1, s, _ = day(m, p, t1, s, apport=r)
        hyp_total = hyp_total + hyp.sum()
    g = torch.autograd.grad(hyp_total, (ks3, fac, a_scale))
    assert all(math.isfinite(float(x)) for x in g) and float(g[0]) > 0.0 and float(g[1]) > 0.0, g


def test_six_slices_are_close_to_twelve(monkeypatch):
    def recession(n):
        p = params()
        m = ds.DeepSliceSoil(n, 64)
        t1, s = f(0.55), torch.full((1, n), 0.58277, dtype=D)
        q = []
        for _ in range(30):
            _, hyp, _, _, t1, s, _ = day(m, p, t1, s)
            q.append(float(hyp))
        return sum(q)
    q3, q6, q12 = recession(3), recession(6), recession(12)
    # L'ecart se reduit quand N double, et six tranches restent a 10 % de douze sur trente jours de recession depuis la saturation.
    assert abs(q6 - q12) < abs(q3 - q6), (q3, q6, q12)
    assert abs(q6 - q12) < 0.10 * q12, (q3, q6, q12)
