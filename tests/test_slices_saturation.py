"""Banc du franchissement de la saturation dans le sol à tranches (`column.slices_saturation_scheme`, 2026-11-30).

Sol à six tranches de 0,33 m (Z2 0,8 m, Z3 1,2 m, profil de 2,15 m), paramètres de la table de Carsel et Parrish (1988), porosité 0,45, K_sat 0,6 m/j, versant de 241 m, facteur de versant 6, huit jours de pluie de 0 à 60 mm, loi des tranches par défaut (Gardner-Kirchhoff). Au Saint-Laurent sud-ouest, 1533 des 2889 tronçons ont un sol profond en loam sableux.

Avec le pas linéairement implicite (« linear », défaut), la jacobienne est prise au début du sous-pas, du côté non saturé ; la tranche passe dans la zone sous pression, où la succion varie de 1/S_s = 1000 m par unité de teneur en eau, et le pas suivant surcorrige. À 64 sous-pas par jour, sable et loam sableux oscillent autour de la saturation dès le premier sous-pas ; le loam sableux monte à θ = 1,73 (environ 1300 m de pression) ; le sable crée 1380 mm d'eau en un jour (une teneur négative refoulée jusqu'à la base, puis mise à zéro). Le schéma « newton » résout le pas implicite par itérations de Newton, résidu écrit sur la teneur en eau (forme mixte de Celia et al. 1990), et arrête un itéré qui franchit la saturation à la saturation, d'où la jacobienne reprend du côté sous pression (Forsyth et al. 1995).
"""
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre.data.van_genuchten_texture import read_table
from meandre.utils import settings
from meandre.vertical import soil_processes

TABLE = "experiments/unified-profile/carsel-parrish-1988.csv"
D = torch.float64
RAIN = [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0]
N_SLICES = 6
# Tolérances du banc.
CREATION_MM_PER_DAY = 1e-3  # eau créée ou détruite par jour
THETA_R_MARGIN = 1e-6  # teneur sous la teneur résiduelle admise (arrondi)
PRESSURE_FACTOR = 2.0  # pression admise : deux fois la charge hydrostatique du profil
OSCILLATION_THETA = 1e-3  # amplitude des variations de teneur d'un sous-pas au suivant au-delà de laquelle une alternance compte comme oscillation
CONVERGENCE_MM = 1.0  # écart d'eau du profil (mm) et d'écoulement hypodermique cumulé (mm) entre 64 (ou 32) et 256 sous-pas
UNSTABLE = "pas lineairement implicite : oscillation autour de la saturation des sols a alpha eleve a 64 sous-pas (banc du 2026-11-30)"


@pytest.fixture(autouse=True)
def _recipe(monkeypatch):
    monkeypatch.setenv("MEANDRE_K_ENTRE_COUCHES", "harmonic")
    monkeypatch.delenv("MEANDRE_VSA_B", raising=False)


def f(x):
    return torch.full((1,), float(x), dtype=D)


def params(cls):
    t = read_table(TABLE)[cls]
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).clone()
    n = f(min(max(t["n"], 1.1), 3.0))
    p.update(thetas1=f(0.50), thetas3=f(0.45), ks1=f(0.43 / 24), ks3=f(0.6 / 24), z2=f(0.8), z3=f(1.2), hillslope_length_m=f(241.0))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = n, f(t["theta_r"]), f(t["alpha_per_m"])
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 6.0}),))
    return p


def simulate(cls, substeps, monkeypatch):
    """Huit jours ; rend l'eau créée par jour (mm), les teneurs de chaque sous-pas (avant la cascade), l'état final, l'hypodermique cumulé (mm)."""
    p = params(cls)
    m = ds.DeepSliceSoil(N_SLICES, substeps)
    trace = []
    cascade = ds.DeepSliceSoil._cascade

    def recorded(t1, s, *a):
        trace.append(s.detach().clone())
        return cascade(t1, s, *a)

    monkeypatch.setattr(ds.DeepSliceSoil, "_cascade", staticmethod(recorded))
    dz = float((p["z2"] + p["z3"]) / N_SLICES)
    water = lambda t1, s: float(p["z1"] * t1 + (s * dz).sum()) * 1000.0
    t1, s = f(0.30), torch.linspace(0.20, 0.44, N_SLICES, dtype=D)[None, :]
    created, hypo = [], 0.0
    for r in RAIN:
        w0 = water(t1, s)
        es = torch.full((1, N_SLICES), 0.2, dtype=D)
        ps_, ph, pb, _, t1, s, _ = m(t1, s, f(r), f(3.0), f(0.0), f(0.0), p, f(1.0), es)
        created.append(water(t1, s) - w0 - (r - float(ps_ + ph + pb) - 1.0 - 1.2))
        hypo += float(ph)
    return dict(created=created, trace=torch.stack(trace)[:, 0, :], s=s[0], t1=float(t1), water=water(t1, s), hypo=hypo, p=p)


def oscillations(trace):
    """Nombre d'allers-retours d'une tranche : trois variations successives de signes alternés, chacune d'amplitude supérieure à OSCILLATION_THETA. Un seul changement de signe est physique (une tranche qui se vidait se remplit quand l'eau remonte de la base saturée) ; deux de suite sont une oscillation du schéma."""
    inc = trace[1:] - trace[:-1]
    big = inc.abs() > OSCILLATION_THETA
    alt = (inc[1:-1] * inc[:-2] < 0) & (inc[2:] * inc[1:-1] < 0) & big[:-2] & big[1:-1] & big[2:]
    return int(alt.sum())


def check(cls, substeps, monkeypatch):
    r = simulate(cls, substeps, monkeypatch)
    p = r["p"]
    depth = float(p["z1"] + p["z2"] + p["z3"])
    cap = float(p["thetas3"]) + settings.get("column.slice_specific_storage_per_m") * PRESSURE_FACTOR * depth
    worst = max(abs(c) for c in r["created"])
    assert worst < CREATION_MM_PER_DAY, f"{cls} : {worst:.3g} mm d'eau creee en un jour"
    assert float(r["trace"].max()) <= cap, f"{cls} : theta max {float(r['trace'].max()):.4f} > {cap:.4f}"
    assert float(r["trace"].min()) >= float(p["theta_r3"]) - THETA_R_MARGIN, f"{cls} : theta min {float(r['trace'].min()):.4f}"
    osc = oscillations(r["trace"])
    assert osc == 0, f"{cls} : {osc} allers-retours de plus de {OSCILLATION_THETA} d'un sous-pas au suivant"
    return r


# Le loam échoue aussi, mais en cours de journée seulement : au deuxième sous-pas la tranche de base monte à 0,4563, six mètres de pression, avant de redescendre ; l'état de fin de journée, seul lu par tests/test_vg_direct.py, reste sous la borne.
LINEAR = [pytest.param(c, marks=pytest.mark.xfail(strict=True, reason=UNSTABLE)) for c in ("sand", "sandy_loam", "loam")] + ["clay"]


@pytest.mark.parametrize("cls", LINEAR)
def test_linear_scheme_at_64_substeps(monkeypatch, cls):
    """Défaut : le pas linéairement implicite échoue sur sable et loam sableux à 64 sous-pas (échec strict attendu)."""
    assert settings.get("column.slices_saturation_scheme") == "linear"
    check(cls, 64, monkeypatch)


def test_linear_scheme_does_not_converge_at_64_substeps(monkeypatch):
    """Défaut, loam sableux : l'eau du profil à 64 sous-pas s'écarte de plus de CONVERGENCE_MM de celle à 256 (constat de l'échec)."""
    a = simulate("sandy_loam", 64, monkeypatch)
    b = simulate("sandy_loam", 256, monkeypatch)
    assert abs(a["water"] - b["water"]) > CONVERGENCE_MM


@pytest.mark.parametrize("cls", ["sand", "sandy_loam", "loam", "clay"])
@pytest.mark.parametrize("substeps", [32, 64])
def test_newton_scheme_is_stable_and_converged(monkeypatch, cls, substeps):
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    r = check(cls, substeps, monkeypatch)
    ref = simulate(cls, 256, monkeypatch)
    assert abs(r["water"] - ref["water"]) < CONVERGENCE_MM, (r["water"], ref["water"])
    assert abs(r["hypo"] - ref["hypo"]) < CONVERGENCE_MM, (r["hypo"], ref["hypo"])


def test_newton_matches_the_converged_linear_scheme(monkeypatch):
    """Les deux schémas convergent vers la même solution : à 256 sous-pas, le linéaire (stable) et Newton s'accordent."""
    a = simulate("sandy_loam", 256, monkeypatch)
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    b = simulate("sandy_loam", 256, monkeypatch)
    assert abs(a["water"] - b["water"]) < CONVERGENCE_MM and abs(a["hypo"] - b["hypo"]) < CONVERGENCE_MM


def test_newton_gradient_is_finite_and_reaches_the_parameters(monkeypatch):
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    p = params("sandy_loam")
    ks3 = p["ks3"].clone().requires_grad_(True)
    alpha = p["vg_alpha3"].clone().requires_grad_(True)
    p["ks3"], p["vg_alpha3"] = ks3, alpha
    m = ds.DeepSliceSoil(N_SLICES, 64)
    t1, s = f(0.30), torch.linspace(0.20, 0.44, N_SLICES, dtype=D)[None, :]
    total = 0.0
    for r in RAIN[:3]:
        _, ph, _, _, t1, s, _ = m(t1, s, f(r), f(3.0), f(0.0), f(0.0), p, f(1.0), torch.full((1, N_SLICES), 0.2, dtype=D))
        total = total + ph.sum()
    gk, ga = torch.autograd.grad(total, (ks3, alpha))
    assert torch.isfinite(gk).all() and torch.isfinite(ga).all()
    assert float(gk.abs()) > 0.0 and float(ga.abs()) > 0.0


def test_unknown_scheme_raises(monkeypatch):
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "picard")
    with pytest.raises(ValueError, match="slices_saturation_scheme"):
        simulate("loam", 4, monkeypatch)


def test_one_newton_iteration_is_enough(monkeypatch):
    """column.slices_newton_iterations : une itération (défaut) et trois donnent le même état ; zéro est refusé."""
    assert settings.SCHEMA["column.slices_newton_iterations"].default == 1
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    one = simulate("sand", 64, monkeypatch)
    monkeypatch.setenv("MEANDRE_TRANCHES_ITERATIONS_NEWTON", "3")
    three = simulate("sand", 64, monkeypatch)
    assert abs(one["water"] - three["water"]) < CONVERGENCE_MM and float((one["s"] - three["s"]).abs().max()) < 1e-3
    monkeypatch.setenv("MEANDRE_TRANCHES_ITERATIONS_NEWTON", "0")
    with pytest.raises(ValueError, match="slices_newton_iterations"):
        simulate("loam", 4, monkeypatch)
