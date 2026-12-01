"""Bancs de l'audit physique du 2026-12-01 sur le sol à tranches (`meandre/vertical/deep_slices.py`), défauts 1, 2, 5, 6 et 7.

Cas d'essai de l'audit : profil de 9 m (médiane de la carte du roc), six tranches de 1,475 m sous une couche 1 de 0,15 m, versant de 241 m (médiane de la table des longueurs de versant), pente de 5,6 % (médiane des tronçons), facteur de versant 100 (centre de la sortie du champ), lit à 0,8 m (médiane de d = 0,26 A^0,287), textures de Carsel et Parrish (1988), conductivité d'interface harmonique, schéma de Newton.

Chaque défaut a un banc qui échoue avec le réglage par défaut (échec strict attendu, marqué xfail) et passe avec le réglage qui le corrige, et le réglage par défaut reste celui du modèle d'avant.
"""
import math
import tomllib
from pathlib import Path

import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre.utils import settings
from meandre.vertical import soil_processes

D = torch.float64
N = 6
RECIPE = Path(__file__).resolve().parents[1] / "experiments" / "unified-profile" / "recipe-profil-tranches-audit-a-1201.toml"
# theta_r, theta_s, alpha (1/m), n, K_s (m/j), Carsel et Parrish (1988), tableaux 2 et 3.
TEX = {"sand": (0.045, 0.43, 14.5, 2.68, 7.13), "sandy_loam": (0.065, 0.41, 7.5, 1.89, 1.06), "loam": (0.078, 0.43, 3.6, 1.56, 0.25), "silt_loam": (0.067, 0.45, 2.0, 1.41, 0.108), "clay": (0.068, 0.38, 0.8, 1.09, 0.048)}
# Réglages qui corrigent chaque défaut (ceux de la recette recipe-profil-tranches-audit-a-1201.toml).
FIX_LAW = {"MEANDRE_TRANCHES_RETENTION": "van_genuchten_ippisch"}
FIX_LATERAL = {"MEANDRE_TRANCHES_LATERAL": "saturated_thickness"}
FIX_GRADIENT = {"MEANDRE_TRANCHES_LATERAL": "saturated_thickness", "MEANDRE_TRANCHES_GRADIENT": "outlet_head"}
FIX_FROST = {"MEANDRE_GEL_FREIN": "per_layer"}
STORAGE_FIX = 1e-4  # emmagasinement specifique de la recette (1/m)
# Tolérances.
BALANCE_MM = 1e-6  # écart de bilan admis (mm)
BELOW_BED_MM = 1.0  # eau venue de sous le lit et sortie par l'écoulement latéral, admise en 120 jours (mm)
RESIDUAL_LATERAL_MM = 0.05  # écoulement latéral admis au 120e jour, nappe revenue au lit (mm/j)
FICTIVE_WATER_MM = 5.0  # eau stockée par compressibilité admise dans un profil de 9 m saturé jusqu'à la surface (mm)
FROST_KEEP = 0.9  # part de l'écoulement latéral sans gel gardée sous 20 cm de gel sans neige
SLOPE_RTOL = 1e-9  # écart relatif admis entre pentes de 0 et 5,6 % quand le lit est dans le profil
BOUSSINESQ_RTOL = 0.05  # écart relatif admis à l'écoulement de Boussinesq 2 f K_s h_o² / L² pour une nappe au repos


@pytest.fixture(autouse=True)
def _recipe(monkeypatch):
    monkeypatch.setenv("MEANDRE_K_ENTRE_COUCHES", "harmonic")
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    for k in ("MEANDRE_VSA_B", "MEANDRE_TRANCHES_RETENTION", "MEANDRE_TRANCHES_LATERAL", "MEANDRE_TRANCHES_GRADIENT", "MEANDRE_TRANCHES_EMMAGASINEMENT", "MEANDRE_GEL_FREIN"):
        monkeypatch.delenv(k, raising=False)


def _set(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))


def T(v):
    return torch.tensor(v, dtype=D)


def params(cases):
    """Un tronçon par cas : dict(tex, bed (None = sans lit), slope, factor, depth)."""
    n = len(cases)
    g = lambda k, d: T([float(c.get(k, d)) for c in cases])
    tex = [TEX[c.get("tex", "loam")] for c in cases]
    thr, ths, al, nn, ks = (T([t[i] for t in tex]) for i in range(5))
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1)[:1].expand(n).clone()
    z1, z2, depth = g("z1", 0.15), g("z2", 0.7), g("depth", 9.0)
    p.update(z1=z1, thetas1=ths, thetas3=ths, ks1=ks / 24, ks3=ks / 24, z2=z2, z3=depth - z1 - z2, hillslope_length_m=g("L", 241.0), slope=g("slope", 0.056), fsa=torch.ones(n, dtype=D), fse=torch.zeros(n, dtype=D), fsi=torch.zeros(n, dtype=D), coef_recharge=torch.zeros(n, dtype=D))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = nn, thr, al
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": g("factor", 100.0)}),))
    if any(c.get("bed") is not None for c in cases):
        p["river_bed_depth_m"] = T([1e9 if c.get("bed") is None else float(c["bed"]) for c in cases])
    return p


def law_of(p, pressured=False):
    return ds.SliceLaw(settings.get("column.slice_retention"), p["thetas3"], p["theta_r3"], p["vg_alpha3"], p["vg_n3"], p["ks3"], settings.get("column.slice_air_entry_m"), settings.get("column.slice_specific_storage_per_m"), pressured_at_saturation=pressured)


def theta_of_psi(law, psi):
    """Teneur en eau de succion donnée (m, négative sous pression), par bissection sur la loi en vigueur : la succion décroît strictement avec la teneur."""
    lo = law.theta_r.expand_as(psi).clone() + 1e-9
    hi = law.thetas.expand_as(psi) + 0.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        wet = law.psi(mid) < psi
        hi = torch.where(wet, mid, hi)
        lo = torch.where(wet, lo, mid)
    return 0.5 * (lo + hi)


def hydrostatic(p, z_wt):
    """État au repos, nappe à la profondeur z_wt (m) : succion z_wt − z au centre de chaque tranche, couche 1 à la succion de son centre."""
    dz = (p["z2"] + p["z3"]) / N
    i = torch.arange(N, dtype=D)
    zc = p["z1"][:, None] + (i[None, :] + 0.5) * dz[:, None]
    law = law_of(p)
    s = theta_of_psi(law, z_wt[:, None] - zc)
    # Couche 1 à la succion de son centre, sur sa propre courbe de van Genuchten (inverse exacte de bv.vg_psi).
    psi1 = torch.clamp(z_wt - 0.5 * p["z1"], min=0.0)
    m1 = 1.0 - 1.0 / p["vg_n1"]
    se1 = (1.0 + (p["vg_alpha1"] * psi1) ** p["vg_n1"]) ** (-m1)
    t1 = p["theta_r1"] + se1 * (p["thetas1"] - p["theta_r1"])
    return torch.minimum(t1, p["thetas1"]), s


def storage_mm(p, t1, s):
    dz = (p["z2"] + p["z3"]) / N
    return 1000.0 * (t1 * p["z1"] + (s * dz[:, None]).sum(1))


def above_bed(p):
    dz = (p["z2"] + p["z3"]) / N
    i = torch.arange(N, dtype=D)
    bed = p["river_bed_depth_m"]
    return torch.minimum(torch.clamp(bed[:, None] - p["z1"][:, None] - i[None, :] * dz[:, None], min=0.0), dz[:, None])


def run(p, t1, s, days, substeps=16, rain=0.0, frost_cm=0.0, swe=0.0):
    """Jours sans ETR ; rend (sorties cumulées en mm, latéral du dernier jour en mm/j, état)."""
    m = ds.DeepSliceSoil(N, substeps, frozen_gate_continuous=True)
    n = t1.shape[0]
    F = lambda x: x if torch.is_tensor(x) else torch.full((n,), float(x), dtype=D)
    out = torch.zeros(n, dtype=D)
    ph = torch.zeros(n, dtype=D)
    with torch.no_grad():
        for _ in range(days):
            ps_, ph, pb, _, t1, s, _ = m(t1, s, F(rain), F(3.0), F(frost_cm), F(swe), p, torch.zeros(n, dtype=D), torch.zeros(n, N, dtype=D))
            out = out + ps_ + ph + pb
    return out, ph, t1, s


# Défaut 1 : loi des tranches.

def test_ippisch_law_matches_the_published_form():
    """van_genuchten_ippisch contre une écriture indépendante d'Ippisch, Vogel et Bastian (2006, éq. 9 et 12) : Se = [1 + (α ψ)^n]^-m / S_c au-delà de l'entrée d'air ψ_e, 1 en deçà ; K = K_s Se^½ {[1 − (1 − (Se S_c)^(1/m))^m] / [1 − (1 − S_c^(1/m))^m]}² ; α, n, θ_r et K_s sont ceux que la colonne pose (vg_alpha3, vg_n3, theta_r3, ks3)."""
    p = params([dict(tex=t) for t in ("sandy_loam", "loam", "silt_loam", "clay")])
    law = ds.SliceLaw("van_genuchten_ippisch", p["thetas3"], p["theta_r3"], p["vg_alpha3"], p["vg_n3"], p["ks3"], 0.02, 1e-3)
    for j, t in enumerate(("sandy_loam", "loam", "silt_loam", "clay")):
        thr, ths, al, n, ks = TEX[t]
        m = 1.0 - 1.0 / n
        sc = (1.0 + (al * 0.02) ** n) ** (-m)
        for psi in (0.02, 0.1, 0.5, 2.0, 10.0):
            se = (1.0 + (al * psi) ** n) ** (-m) / sc
            k = ks / 24 * se ** 0.5 * ((1.0 - (1.0 - (se * sc) ** (1.0 / m)) ** m) / (1.0 - (1.0 - sc ** (1.0 / m)) ** m)) ** 2
            theta = torch.full((4, 1), thr + se * (ths - thr), dtype=D)
            assert float(law.psi(theta)[j, 0]) == pytest.approx(psi, rel=1e-6)
            assert float(law.k(theta)[j, 0]) == pytest.approx(k, rel=1e-6)
        sat = torch.full((4, 1), ths, dtype=D)
        assert float(law.k(sat)[j, 0]) == pytest.approx(ks / 24, rel=1e-12)


def _k_ratio_at_se(se):
    p = params([dict(tex="loam")])
    law = law_of(p)
    theta = p["theta_r3"][:, None] + se * (p["thetas3"] - p["theta_r3"])[:, None]
    return float(law.k(theta) / law.ks)


@pytest.mark.xfail(strict=True, reason="defaut 1 : loi de Gardner par defaut, K = K_s Se (0,7 a Se = 0,7)")
def test_default_slice_conductivity_is_mualem():
    """Loam à Se = 0,7 : Mualem-van Genuchten donne K / K_s = 0,020 (audit, b3_lois.py) ; la loi par défaut donne 0,7."""
    assert _k_ratio_at_se(0.7) < 0.05


def test_fixed_slice_conductivity_is_mualem(monkeypatch):
    _set(monkeypatch, FIX_LAW)
    assert _k_ratio_at_se(0.7) < 0.05


@pytest.mark.parametrize("cls", ["sand", "sandy_loam", "loam", "clay"])
def test_ippisch_is_stable_under_newton(monkeypatch, cls):
    """Banc du franchissement de la saturation (tests/test_slices_saturation.py) sous la loi de Mualem-van Genuchten et les réglages de la recette : aucune eau créée, aucune teneur hors bornes, aucune oscillation à 64 sous-pas."""
    from tests import test_slices_saturation as sat
    _set(monkeypatch, FIX_LAW | FIX_GRADIENT | {"MEANDRE_TRANCHES_EMMAGASINEMENT": STORAGE_FIX})
    sat.check(cls, 64, monkeypatch)


CLAY_NOT_CONVERGED = "argile (n = 1,1) sous Mualem : erreur de troncature en temps du pas implicite, eau du profil 754,5 / 750,9 / 745,5 / 742,5 mm a 64 / 128 / 256 / 512 sous-pas en huit jours (premier ordre ; trois iterations de Newton donnent les memes chiffres) ; la conductivite de la tranche 1, raide en teneur, est surestimee par la linearisation de l'echange avec la couche 1"


@pytest.mark.parametrize("cls", ["sand", "sandy_loam", "loam", pytest.param("clay", marks=pytest.mark.xfail(strict=True, reason=CLAY_NOT_CONVERGED))])
def test_ippisch_is_converged_at_64_substeps(monkeypatch, cls):
    from tests import test_slices_saturation as sat
    _set(monkeypatch, FIX_LAW | FIX_GRADIENT | {"MEANDRE_TRANCHES_EMMAGASINEMENT": STORAGE_FIX})
    r = sat.simulate(cls, 64, monkeypatch)
    ref = sat.simulate(cls, 256, monkeypatch)
    assert abs(r["water"] - ref["water"]) < sat.CONVERGENCE_MM and abs(r["hypo"] - ref["hypo"]) < sat.CONVERGENCE_MM


# Défaut 2 : seule la zone saturée au-dessus du lit s'écoule.

def _recession(monkeypatch, env, tex, days=120):
    """Nappe au repos à 0,3 m sous la surface, lit à 0,8 m ; jours sans pluie ni ETR. Rend l'eau venue de sous le lit (sorties moins la baisse du stock au-dessus du lit), le latéral du dernier jour et l'écart de bilan."""
    _set(monkeypatch, env)
    p = params([dict(tex=tex, bed=0.8)])
    t1, s = hydrostatic(p, T([0.3]))
    a = above_bed(p)
    up = lambda t1, s: 1000.0 * (t1 * p["z1"] + (s * a).sum(1))
    w0, u0 = storage_mm(p, t1, s), up(t1, s)
    out, last, t1, s = run(p, t1, s, days)
    from_below = float(out - torch.clamp(u0 - up(t1, s), min=0.0))
    return from_below, float(last), float(w0 - storage_mm(p, t1, s) - out), float(out)


@pytest.mark.xfail(strict=True, reason="defaut 2 : l'ecoulement lateral draine l'eau non saturee et vide le stock sous le lit")
@pytest.mark.parametrize("tex", ["loam", "clay"])
def test_default_lateral_drains_below_the_bed(monkeypatch, tex):
    from_below, last, balance, _ = _recession(monkeypatch, {}, tex)
    assert abs(balance) < BALANCE_MM
    assert from_below < BELOW_BED_MM and last < RESIDUAL_LATERAL_MM


@pytest.mark.parametrize("tex", ["sandy_loam", "loam", "silt_loam", "clay"])
def test_saturated_thickness_keeps_the_water_below_the_bed(monkeypatch, tex):
    # Emmagasinement de la recette : la zone saturée sous le lit rend S_s Δh H d'eau élastique quand la nappe baisse de Δh = 0,5 m (8,2 m sous le lit : 4,1 mm à 1e-3 /m, 0,4 mm à 1e-4).
    from_below, last, balance, out = _recession(monkeypatch, FIX_LAW | FIX_LATERAL | {"MEANDRE_TRANCHES_EMMAGASINEMENT": STORAGE_FIX}, tex)
    assert abs(balance) < BALANCE_MM
    assert out > 0.0
    assert from_below < BELOW_BED_MM, from_below
    assert last < RESIDUAL_LATERAL_MM, last


def test_unsaturated_slice_has_no_lateral_flow(monkeypatch):
    """Nappe à 0,9 m, sous le lit à 0,8 m : aucune tranche n'a d'eau sous pression au-dessus du lit, l'écoulement latéral du premier jour est nul."""
    _set(monkeypatch, FIX_LAW | FIX_LATERAL)
    p = params([dict(tex=t, bed=0.8) for t in ("loam", "clay")])
    t1, s = hydrostatic(p, T([1.0, 1.0]))
    _, last, _, _ = run(p, t1, s, 1)
    assert float(last.abs().max()) == 0.0


def test_saturated_thickness_without_bed_counts_the_whole_saturated_zone(monkeypatch):
    """Sans lit, nappe au repos à 3 m : l'écoulement du premier jour vaut f K_s h (sin β + 2 h / L) / L, h = 9 − 3 = 6 m, à 5 % près (la nappe baisse en cours de journée)."""
    _set(monkeypatch, FIX_LAW | FIX_LATERAL)
    p = params([dict(tex="loam", factor=1.0)])
    t1, s = hydrostatic(p, T([3.0]))
    _, last, _, _ = run(p, t1, s, 1)
    h, ks, L = 6.0, 0.25, 241.0
    expected = 1.0 * ks * h * (math.sin(math.atan(0.056)) + 2.0 * h / L) / L * 1000.0
    assert float(last) == pytest.approx(expected, rel=BOUSSINESQ_RTOL)


# Défaut 6 : charge motrice.

def _first_day(monkeypatch, env, cases, z_wt):
    _set(monkeypatch, env)
    p = params(cases)
    t1, s = hydrostatic(p, T([z_wt] * len(cases)))
    _, last, _, _ = run(p, t1, s, 1)
    return last


@pytest.mark.xfail(strict=True, reason="defaut 6 : le gradient porte sin(beta) meme quand le lit est dans le profil")
def test_default_gradient_depends_on_terrain_slope(monkeypatch):
    q = _first_day(monkeypatch, FIX_LATERAL, [dict(bed=2.0, slope=0.0, factor=1.0), dict(bed=2.0, slope=0.056, factor=1.0)], 0.5)
    assert float(q[1]) == pytest.approx(float(q[0]), rel=SLOPE_RTOL)


def test_outlet_head_with_bed_in_profile(monkeypatch):
    """Lit à 2 m dans le profil, nappe au repos à 0,5 m : même écoulement pour une pente de 0 et de 5,6 %, égal à Boussinesq 2 f K_s h_o² / L², h_o = 1,5 m."""
    q = _first_day(monkeypatch, FIX_GRADIENT, [dict(bed=2.0, slope=0.0, factor=1.0), dict(bed=2.0, slope=0.056, factor=1.0)], 0.5)
    assert float(q[1]) == pytest.approx(float(q[0]), rel=SLOPE_RTOL)
    expected = 2.0 * 1.0 * 0.25 * 1.5 ** 2 / 241.0 ** 2 * 1000.0
    assert float(q[0]) == pytest.approx(expected, rel=BOUSSINESQ_RTOL)
    assert float(q[0]) > 0.0


def test_bed_below_the_bedrock_drains_at_the_contact(monkeypatch):
    """Lit sous le roc (profil de 9 m, versant de 241 m, pente 5,6 %) : la nappe perchée sur le roc sort au contact sol-roc, au pied du versant. Lit à 30 m, sous le pied du contact (9 + 120,5 sin β = 15,7 m) : charge h + (L / 2) sin β, écoulement f K_s h (sin β + 2 h / L) / L. Lit à 12 m, entre la base moyenne et le pied du contact : l'exutoire est le lit, charge h + 3 m, écoulement 2 f K_s h (h + 3) / L². Nappe au repos à 3 m (h = 6 m), un jour, à 5 % près."""
    q = _first_day(monkeypatch, FIX_GRADIENT, [dict(bed=30.0, factor=1.0), dict(bed=12.0, factor=1.0)], 3.0)
    h, ks, L = 6.0, 0.25, 241.0
    sin_b = math.sin(math.atan(0.056))
    assert float(q[0]) == pytest.approx(ks * h * (sin_b + 2.0 * h / L) / L * 1000.0, rel=BOUSSINESQ_RTOL)
    assert float(q[1]) == pytest.approx(2.0 * ks * h * (h + 3.0) / L ** 2 * 1000.0, rel=BOUSSINESQ_RTOL)


@pytest.mark.parametrize("bed", [2.0, 12.0, 30.0])
def test_outlet_head_balance_with_rain(monkeypatch, bed):
    """Trente jours de pluies et de jours secs, lit dans le profil, entre la base et le pied du contact, et sous le roc : bilan fermé."""
    _set(monkeypatch, FIX_LAW | FIX_GRADIENT | {"MEANDRE_TRANCHES_EMMAGASINEMENT": STORAGE_FIX})
    p = params([dict(tex=t, bed=bed) for t in ("sandy_loam", "loam", "clay")])
    t1, s = hydrostatic(p, T([1.0, 1.0, 1.0]))
    w0 = storage_mm(p, t1, s)
    total = torch.zeros(3, dtype=D)
    rain = [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0] * 4
    for r_ in rain:
        out, _, t1, s = run(p, t1, s, 1, rain=r_)
        total = total + out
    balance = w0 + sum(rain) - storage_mm(p, t1, s) - total
    assert float(balance.abs().max()) < 1e-5


def test_outlet_head_is_continuous_with_the_slope_term(monkeypatch):
    """Sans lit, ou lit sous le pied du substratum (9 + 241 / 2 sin β ≈ 15,7 m), outlet_head redonne sin β + 2 h / L ; lit entre la base et ce pied, valeur intermédiaire."""
    cases = [dict(bed=None, factor=1.0), dict(bed=20.0, factor=1.0), dict(bed=12.0, factor=1.0), dict(bed=9.0, factor=1.0)]
    a = _first_day(monkeypatch, FIX_LATERAL, cases, 3.0)
    b = _first_day(monkeypatch, FIX_GRADIENT, cases, 3.0)
    assert float(b[0]) == pytest.approx(float(a[0]), rel=1e-9)
    assert float(b[1]) == pytest.approx(float(a[0]), rel=1e-9)
    assert float(b[3]) < float(b[2]) < float(b[0])


def test_unknown_lateral_settings_raise(monkeypatch):
    p = params([dict()])
    t1, s = hydrostatic(p, T([3.0]))
    monkeypatch.setenv("MEANDRE_TRANCHES_LATERAL", "darcy")
    with pytest.raises(ValueError, match="slice_lateral_flow"):
        run(p, t1, s, 1)
    monkeypatch.setenv("MEANDRE_TRANCHES_LATERAL", "mean_conductivity")
    monkeypatch.setenv("MEANDRE_TRANCHES_GRADIENT", "outlet_head")
    with pytest.raises(ValueError, match="saturated_thickness"):
        run(p, t1, s, 1)


# Défaut 7 : emmagasinement spécifique.

def _fictive_water(monkeypatch, env):
    """Eau stockée par compressibilité dans un profil de 9 m au repos, nappe à la surface : stock moins celui des tranches à θ_s (mm)."""
    _set(monkeypatch, env)
    p = params([dict(tex="loam")])
    _, s = hydrostatic(p, T([0.0]))
    dz = (p["z2"] + p["z3"]) / N
    return float(1000.0 * ((s - p["thetas3"][:, None]) * dz[:, None]).sum())


@pytest.mark.xfail(strict=True, reason="defaut 7 : S_s = 1e-3 /m, environ 40 mm d'eau fictive sur 9 m")
def test_default_specific_storage_is_physical(monkeypatch):
    assert _fictive_water(monkeypatch, {}) < FICTIVE_WATER_MM


def test_recipe_specific_storage_is_physical(monkeypatch):
    w = _fictive_water(monkeypatch, {"MEANDRE_TRANCHES_EMMAGASINEMENT": STORAGE_FIX})
    assert 0.0 < w < FICTIVE_WATER_MM


# Défaut 5 : frein du gel.

def _frost_ratio(monkeypatch, env):
    """Nappe au repos à 0,3 m, lit à 0,8 m ; un jour à 15 cm de gel (la couche 1 entière, aucune tranche) et un jour à 20 cm (5 cm de la première tranche, 3 %), sans neige : rapport des écoulements latéraux. La référence gèle déjà la couche 1, dont le drainage vers la tranche 1 est coupé à bon droit dans les deux cas."""
    _set(monkeypatch, env)
    p = params([dict(bed=0.8), dict(bed=0.8)])
    t1, s = hydrostatic(p, T([0.3, 0.3]))
    _, last, _, _ = run(p, t1, s, 1, frost_cm=T([15.0, 20.0]))
    return float(last[1]) / max(float(last[0]), 1e-12)


@pytest.mark.xfail(strict=True, reason="defaut 5 : 20 cm de gel coupent l'ecoulement lateral de tout le profil")
def test_default_frost_brake_spares_unfrozen_slices(monkeypatch):
    assert _frost_ratio(monkeypatch, FIX_LATERAL) > FROST_KEEP


def test_per_slice_frost_brake_spares_unfrozen_slices(monkeypatch):
    """Frein par tranche : 20 cm de gel gèlent 5 cm de la première tranche (3 %), le reste du profil s'écoule."""
    assert _frost_ratio(monkeypatch, FIX_LATERAL | FIX_FROST) > FROST_KEEP


# Recette : les correctifs y sont posés.

def test_recipe_sets_the_fixes():
    cfg = tomllib.loads(RECIPE.read_text(encoding="utf-8"))
    col = cfg["column"]
    assert col["slice_retention"] == "van_genuchten_ippisch"
    assert col["slice_lateral_flow"] == "saturated_thickness"
    assert col["slice_lateral_gradient"] == "outlet_head"
    assert col["slice_specific_storage_per_m"] == STORAGE_FIX
    assert col["frozen_throttle"] == "per_layer"


def test_defaults_are_unchanged():
    assert settings.SCHEMA["column.slice_retention"].default == "gardner_kirchhoff"
    assert settings.SCHEMA["column.slice_lateral_flow"].default == "mean_conductivity"
    assert settings.SCHEMA["column.slice_lateral_gradient"].default == "terrain_slope"
    assert settings.SCHEMA["column.slice_specific_storage_per_m"].default == 1e-3
    assert settings.SCHEMA["column.frozen_throttle"].default == "layer1"


# Défaut 9 : intensité de la pluie.

def _storm_runoff(monkeypatch, env):
    """Argile (K_s 2 mm/h), couche 1 sèche (nappe à 3 m), 30 mm dans la journée ; ruissellement de surface du jour (mm)."""
    _set(monkeypatch, env)
    p = params([dict(tex="clay")])
    t1, s = hydrostatic(p, T([3.0]))
    m = ds.DeepSliceSoil(N, 48, frozen_gate_continuous=True)
    F = lambda x: torch.full((1,), float(x), dtype=D)
    with torch.no_grad():
        ps_, ph, pb, _, t1b, sb, _ = m(t1, s, F(30.0), F(3.0), F(0.0), F(0.0), p, F(0.0), torch.zeros(1, N, dtype=D))
    balance = float(storage_mm(p, t1, s) + 30.0 - storage_mm(p, t1b, sb) - ps_ - ph - pb)
    return float(ps_), balance


@pytest.mark.xfail(strict=True, reason="defaut 9 : pluie etalee sur 24 h, l'orage s'infiltre entier")
def test_default_storm_makes_infiltration_excess_runoff(monkeypatch):
    assert _storm_runoff(monkeypatch, {})[0] > 10.0


def test_storm_duration_makes_infiltration_excess_runoff(monkeypatch):
    """30 mm en 3 h sur une argile de 2 mm/h : au moins 30 − 3 × 2 = 24 mm ruissellent ; bilan fermé."""
    runoff, balance = _storm_runoff(monkeypatch, {"MEANDRE_TRANCHES_DUREE_PLUIE": 3.0})
    assert runoff >= 24.0 - 1e-6
    assert abs(balance) < BALANCE_MM
    monkeypatch.setenv("MEANDRE_TRANCHES_DUREE_PLUIE", "30")
    with pytest.raises(ValueError, match="slice_rain_duration_hours"):
        _storm_runoff(monkeypatch, {})


def test_per_slice_frost_brake_reads_the_frost_module_share(monkeypatch):
    """Part gelée par tranche posée par le module de gel (p["frozen_share_slices"], interface de la branche du gel) : elle prime sur la profondeur de gel passée en argument, sans seuil de neige. Tranche 1 gelée à moitié, les autres non : seul l'écoulement de la tranche 1 est freiné, de moitié ; toutes gelées : plus d'écoulement latéral."""
    _set(monkeypatch, FIX_LATERAL | FIX_FROST)
    p = params([dict(bed=None, factor=1.0)] * 3)
    t1, s = hydrostatic(p, T([0.3, 0.3, 0.3]))
    p["frozen_share_slices"] = torch.tensor([[0.0] * N, [0.5] + [0.0] * (N - 1), [1.0] * N], dtype=D)
    _, last, _, _ = run(p, t1, s, 1, substeps=4, frost_cm=T([0.0, 0.0, 0.0]), swe=T([0.0, 50.0, 50.0]))
    assert 0.5 * float(last[0]) < float(last[1]) < float(last[0])
    assert float(last[2]) == 0.0
