"""Banc de la courbe de van Genuchten paramétrée directement (`column.vg_direct`, 2026-11-30).

Avec le réglage, alpha et n de la couche 1 (sorties vg_alpha_1, vg_n_1) et du sol profond (vg_alpha_deep, vg_n_deep, couches 2 et 3 et tranches) sont appris par tronçon ; theta_s est la porosité apprise, theta_r celui de la classe de texture USDA du tronçon dans la table de Carsel et Parrish (1988). Ni capacité au champ ni point de flétrissement. Sans le réglage, rien ne change.
"""
import dataclasses
import math

import numpy as np
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre import priors
from meandre.data.van_genuchten_texture import CLASSES, per_reach, read_table, usda_class
from meandre.model import HydroModel
from meandre.probes.field_outputs import flow_gradient_by_output, synthetic_case
from meandre.spatial.field_network import VG_DIRECT_FIELDS
from meandre.utils import settings
from meandre.vertical import soil_processes

TABLE = "experiments/unified-profile/carsel-parrish-1988.csv"
D = torch.float64
# Une texture par tronçon du cas fabriqué (sable, argile) : sable, loam, loam limoneux, argile, argile limoneuse, loam sableux.
TEXTURES = ((0.92, 0.03), (0.40, 0.20), (0.20, 0.15), (0.20, 0.60), (0.05, 0.45), (0.65, 0.10))
EXPECTED = ("sand", "loam", "silt_loam", "clay", "silty_clay", "sandy_loam")
RETENTION_OUTPUTS = {f"{k}_{i}" for k in ("theta_fc", "theta_wp") for i in (1, 2, 3)}


def _texture():
    sand = np.array([t[0] for t in TEXTURES])
    clay = np.array([t[1] for t in TEXTURES])
    return {layer: (sand.copy(), clay.copy()) for layer in (1, 2, 3)}


def _direct(slices=0):
    settings.override("column.retention", "van_genuchten", force=True)
    settings.override("column.water_stress", "matric", force=True)
    settings.override("column.vg_direct", True, force=True)
    settings.override("column.vg_texture_table", TABLE, force=True)
    settings.override("column.interlayer_conductivity", "harmonic", force=True)
    if slices:
        settings.override("column.deep_slices", slices, force=True)
        settings.override("column.n_substeps", 8, force=True)


def _model(slices=0):
    """Modèle du cas fabriqué, priors de van Genuchten adoptés au centre de la table, teneur résiduelle posée."""
    torch.manual_seed(0)
    case = synthetic_case()
    if slices:
        case["territorial"].physical["hillslope_length_m"] = torch.full((6,), 241.0)
    model = HydroModel(n_nodes=6, n_forcing=6)
    if slices:
        model.vertical_column.soil_profile = soil_processes.from_toml({"layers": 3, "process": [{"layer": 3, "kind": "lateral", "form": "BASE_DUPUIT", "factor": 6.0}]})
    settings.override("priors.keys", ",".join(VG_DIRECT_FIELDS), force=True)
    pri = priors.soil_priors(6, _texture())
    enc = model.spatial_encoder
    enc.adopt_priors(case["node_coords"], case["territorial"].to_tensor(), pri, preserve=False, start_at_center=tuple(VG_DIRECT_FIELDS))
    vgt = priors.vg_table_per_reach(6, _texture())
    model.vertical_column.set_vg_residual(vgt["1"]["theta_r"], vgt["deep"]["theta_r"])
    return model, case


def test_defaults_leave_the_model_unchanged():
    assert settings.SCHEMA["column.vg_direct"].default is False
    assert settings.get("column.vg_direct") is False
    assert settings.get("column.vg_texture_table") is None


def test_usda_triangle_gives_one_class_everywhere():
    s, c = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
    ok = s + c <= 1.0 + 1e-12
    cls = usda_class(s[ok], c[ok])
    assert (cls != "").all()
    assert set(cls) == set(CLASSES)
    assert tuple(usda_class(*zip(*TEXTURES))) == EXPECTED
    assert usda_class(0.08, 0.05)[()] == "silt"
    assert usda_class(0.30, 0.33)[()] == "clay_loam"
    assert usda_class(0.10, 0.33)[()] == "silty_clay_loam"
    assert usda_class(0.60, 0.25)[()] == "sandy_clay_loam"
    assert usda_class(0.52, 0.40)[()] == "sandy_clay"
    assert usda_class(0.82, 0.05)[()] == "loamy_sand"


def test_table_is_carsel_and_parrish():
    t = read_table(TABLE)
    assert set(t) == set(CLASSES)
    assert t["loam"] == {"theta_r": 0.078, "theta_s": 0.43, "alpha_per_m": 3.6, "n": 1.56}
    assert t["sand"]["alpha_per_m"] == 14.5 and t["clay"]["n"] == 1.09
    v = per_reach(np.array([np.nan, 0.92]), np.array([np.nan, 0.03]), t, priors.LOAM)
    assert list(v["class"]) == ["loam", "sand"] and list(v["known"]) == [False, True]


def test_default_column_does_not_read_the_new_outputs():
    """Sans le réglage, déplacer les quatre sorties nouvelles ne change pas le débit au bit près."""
    torch.manual_seed(0)
    case = synthetic_case()
    model = HydroModel(n_nodes=6, n_forcing=6)
    with torch.no_grad():
        q0 = model.simulate(**case)[0].clone()
        names = [f.name for f in dataclasses.fields(type(model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())))]
        for k in VG_DIRECT_FIELDS:
            model.spatial_encoder.fc_out.bias[names.index(k)] += 3.0
        q1 = model.simulate(**case)[0]
    assert torch.equal(q0, q1)


def test_retention_starts_at_the_table_of_each_reach():
    _direct()
    model, case = _model()
    t = read_table(TABLE)
    sp = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    lo_n, hi_n = model.spatial_encoder.bounds["vg_n_1"][:2]
    alpha = torch.tensor([t[c]["alpha_per_m"] for c in EXPECTED], dtype=torch.float32)
    n = torch.tensor([min(max(t[c]["n"], lo_n), hi_n) for c in EXPECTED], dtype=torch.float32)
    thr = torch.tensor([t[c]["theta_r"] for c in EXPECTED], dtype=D)
    for k, ref in (("vg_alpha_1", alpha), ("vg_alpha_deep", alpha), ("vg_n_1", n), ("vg_n_deep", n)):
        torch.testing.assert_close(getattr(sp, k).float(), ref, rtol=1e-6, atol=0.0)
    # Les argiles (n = 1,09 chez Carsel et Parrish) partent à la borne déclarée.
    assert float(sp.vg_n_1[3]) == pytest.approx(1.1, rel=1e-6)
    _, soil, et = model.vertical_column.params_from_nerf(sp, case["territorial"], case["node_coords"])
    for i, part in ((1, "1"), (2, "deep"), (3, "deep")):
        torch.testing.assert_close(soil[f"vg_alpha{i}"].float(), alpha, rtol=1e-6, atol=0.0)
        torch.testing.assert_close(soil[f"vg_n{i}"].float(), n, rtol=1e-6, atol=0.0)
        torch.testing.assert_close(soil[f"theta_r{i}"].double(), thr, rtol=1e-6, atol=0.0)
        torch.testing.assert_close(soil[f"thetas{i}"], getattr(sp, f"porosity_{i}"))
    # Courbe de rétention : la succion à mi-saturation effective est celle de la formule de van Genuchten aux valeurs de la table.
    ths = soil["thetas1"].double()
    theta = thr + 0.5 * (ths - thr)
    psi = bv.vg_psi(theta, ths, soil["vg_n1"].double(), soil["theta_r1"].double(), soil["vg_alpha1"].double())
    nn = n.double()
    ref = (0.5 ** (-1.0 / (1.0 - 1.0 / nn)) - 1.0) ** (1.0 / nn) / alpha.double()
    torch.testing.assert_close(psi, ref, rtol=1e-5, atol=0.0)
    assert et["thetacc"] is None and et["thetapf"] is None
    assert not any(k.startswith(("thetacc", "thetapf")) for k in soil)


def test_direct_requires_matric_stress_and_the_residual():
    _direct()
    model, case = _model()
    sp = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    settings.override("column.water_stress", "available_water", force=True)
    with pytest.raises(ValueError, match="matric"):
        model.vertical_column.params_from_nerf(sp, case["territorial"], case["node_coords"])
    settings.override("column.water_stress", "matric", force=True)
    model.vertical_column.vg_residual = None
    with pytest.raises(ValueError, match="residuelle"):
        model.vertical_column.params_from_nerf(sp, case["territorial"], case["node_coords"])


@pytest.mark.parametrize("slices", [0, 4])
def test_gradient_reaches_the_new_outputs_and_not_the_old_retention(slices):
    _direct(slices)
    model, case = _model(slices)
    g = flow_gradient_by_output(model, **case)
    for k in VG_DIRECT_FIELDS:
        assert g[k] > 0.0 and math.isfinite(g[k]), (k, g[k])
    for k in RETENTION_OUTPUTS | {"vg_n"}:
        assert g[k] == 0.0, (k, g[k])


@pytest.mark.parametrize("slices", [0, 4])
def test_field_capacity_and_wilting_point_are_never_read(slices):
    """Capacité au champ et point de flétrissement mis à NaN : la simulation reste finie et identique au bit."""
    _direct(slices)
    model, case = _model(slices)
    with torch.no_grad():
        q0 = model.simulate(**case)[0].clone()

    def poison(_module, _inputs, out):
        nan = torch.full_like(out.porosity_1, float("nan"))
        return dataclasses.replace(out, **{k: nan for k in RETENTION_OUTPUTS})

    handle = model.spatial_encoder.register_forward_hook(poison)
    try:
        with torch.no_grad():
            q1 = model.simulate(**case)[0]
    finally:
        handle.remove()
    assert torch.isfinite(q1).all()
    assert torch.equal(q0, q1)


# Avec 64 sous-pas par jour (recette du 29 novembre) et des tranches de 0,33 m, les courbes raides des sables (alpha 14,5 1/m) et des loams
# sableux (7,5 1/m) font osciller les tranches de part et d'autre de la saturation : le pas lineairement implicite prend sa jacobienne du
# cote non sature, la tranche passe dans la zone sous pression ou la succion varie de 1/S_s = 1000 m par unite de teneur en eau, et le pas
# suivant surcorrige. Le sable cree alors de l'eau (une teneur negative refoulee jusqu'a la base, mise a zero), le loam sableux monte a
# 1300 m de pression. A 128 sous-pas, les deux restent dans la borne hydrostatique (banc du 2026-11-30).
UNSTABLE = "64 sous-pas : oscillation autour de la saturation des sols a alpha eleve (banc du 2026-11-30)"


@pytest.mark.parametrize("cls,substeps", [pytest.param("sand", 64, marks=pytest.mark.xfail(strict=True, reason=UNSTABLE)), pytest.param("sandy_loam", 64, marks=pytest.mark.xfail(strict=True, reason=UNSTABLE)), ("sand", 128), ("sandy_loam", 128), ("loam", 64), ("clay", 64)])
def test_slices_close_the_water_balance_with_direct_parameters(monkeypatch, cls, substeps):
    """Sol à tranches aux paramètres de la table (alpha, n, theta_r), porosité de la couche : le bilan ferme à 1e-6 mm et la pression ne dépasse pas deux fois la charge hydrostatique de la colonne."""
    monkeypatch.setenv("MEANDRE_K_ENTRE_COUCHES", "harmonic")
    t = read_table(TABLE)[cls]
    f = lambda x: torch.full((1,), float(x), dtype=D)
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1).clone()
    n = f(min(max(t["n"], 1.1), 3.0))
    p.update(thetas1=f(0.50), thetas3=f(0.45), ks1=f(0.43 / 24), ks3=f(0.6 / 24), z2=f(0.8), z3=f(1.2), hillslope_length_m=f(241.0))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = n, f(t["theta_r"]), f(t["alpha_per_m"])
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 6.0}),))
    m = ds.DeepSliceSoil(6, substeps)
    t1, s = f(0.30), torch.linspace(0.20, 0.44, 6, dtype=D)[None, :]
    dz = float((p["z2"] + p["z3"]) / 6)
    water = lambda t1, s: float(p["z1"] * t1 + (s * dz).sum()) * 1000.0
    w0 = water(t1, s)
    depth = float(p["z1"] + p["z2"] + p["z3"])
    cap = 0.45 + settings.get("column.slice_specific_storage_per_m") * 2.0 * depth
    out_mm = 0.0
    peak = 0.0
    rain = [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0]
    for r in rain:
        es = torch.full((1, 6), 0.2, dtype=D)
        ps_, ph, pb, rech, t1, s, _ = m(t1, s, f(r), f(3.0), f(0.0), f(0.0), p, f(1.0), es)
        out_mm += float(ps_ + ph + pb) + 1.0 + 1.2
        peak = max(peak, float(s.max()))
    assert torch.isfinite(s).all()
    assert abs(w0 + sum(rain) - out_mm - water(t1, s)) < 1e-6
    assert peak <= cap, (peak, cap)


def test_declared_centers_and_spreads():
    """Centres des sorties sans prior : le loam de la table, texture de repli ; écarts-types du rappel lus dans [priors]."""
    from meandre.spatial.field_network import _log_center
    loam = read_table(TABLE)["loam"]
    for k in ("field_constraints.log_center_vg_alpha_1", "field_constraints.log_center_vg_alpha_deep"):
        assert settings.get(k) == loam["alpha_per_m"]
    for k in ("field_constraints.log_center_vg_n_1", "field_constraints.log_center_vg_n_deep"):
        assert settings.get(k) == loam["n"]
    assert _log_center("vg_n_deep") == loam["n"]
    _direct()
    pri = priors.soil_priors(6, _texture())
    assert pri["vg_alpha_1"][1] == settings.get("priors.sigma_vg_alpha") == 0.5
    assert pri["vg_n_deep"][1] == settings.get("priors.sigma_vg_n") == 0.08
