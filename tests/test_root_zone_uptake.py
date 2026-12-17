"""Banc du prélèvement racinaire par la zone racinaire (`column.root_uptake = root_zone`), écrit le 2026-12-01 (audit physique, défaut n° 4, registre R699).

Sous le sol à tranches, le stress hydrique de la couche 3 était lu sur sa teneur moyenne jusqu'au roc, donc sur la nappe, et l'eau prise à la couche 3 était répartie sur toutes les tranches jusqu'au roc. L'audit mesurait 477 à 479 mm évaporés sur 480 de demande après 120 jours sans pluie. Ici la sécheresse part d'un profil de 9 m à l'équilibre hydrostatique, nappe à 4 m sous la surface, racines à 1,5 m, indice foliaire 5, demande de 4 mm/j : une forêt sur loam dispose d'environ 150 à 250 mm d'eau utile sur sa zone racinaire, et son évapotranspiration doit chuter bien avant le jour 120.

Textures de Carsel et Parrish (1988) (theta_r, theta_s, alpha en 1/m, n, K_s en m/j), profil de 9 m, couche 1 de 0,15 m, six tranches, versant de 241 m, pente de 5,6 %, facteur de versant 100, lit à 0,8 m : les valeurs médianes du domaine de l'audit.
"""
import pytest
import torch

import meandre.hydrotel.bv3c2 as bv
import meandre.vertical.deep_slices as ds
from meandre.hydrotel.et import calcule_etr, log_suction_vg, root_fractions, root_zone_uptake
from meandre.utils import settings
from meandre.vertical import soil_processes
from meandre.vertical.hydrotel_column import compartment_bounds

D = torch.float64
N = 6
TEXTURES = {"sandy_loam": (0.065, 0.41, 7.5, 1.89, 1.06), "loam": (0.078, 0.43, 3.6, 1.56, 0.25), "silt_loam": (0.067, 0.45, 2.0, 1.41, 0.108), "clay": (0.068, 0.38, 0.8, 1.09, 0.048)}
DEMAND_MM = 4.0
DAYS = 120
ROOT_M = 1.5
LAI = 5.0
WATER_TABLE_M = 4.0


@pytest.fixture(autouse=True)
def _recipe(monkeypatch):
    monkeypatch.setenv("MEANDRE_K_ENTRE_COUCHES", "harmonic")
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    monkeypatch.delenv("MEANDRE_VSA_B", raising=False)


def f(x, n=1):
    return torch.full((n,), float(x), dtype=D)


def params(texture):
    thr, ths, alpha, n_vg, ks = TEXTURES[texture]
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.056, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1)[:1].clone()
    p.update(z1=f(0.15), z2=f(0.7), z3=f(8.15), thetas1=f(ths), thetas3=f(ths), ks1=f(ks / 24), ks3=f(ks / 24), hillslope_length_m=f(241.0), slope=f(0.056), river_bed_depth_m=f(0.8), coef_recharge=f(0.0))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = f(n_vg), f(thr), f(alpha)
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 100.0}),))
    return p


def equilibrium(p, depth_m):
    """Teneurs de la couche 1 et des tranches à l'équilibre hydrostatique, nappe à depth_m sous la surface (van Genuchten au centre de chaque compartiment)."""
    tops, bottoms = compartment_bounds(p["z1"], p["z2"], p["z3"], N)
    psi = torch.clamp(depth_m - 0.5 * (tops + bottoms), min=0.0)
    m = 1.0 - 1.0 / p["vg_n3"]
    se = (1.0 + (p["vg_alpha3"][:, None] * psi) ** p["vg_n3"][:, None]) ** (-m[:, None])
    theta = p["theta_r3"][:, None] + (p["thetas3"] - p["theta_r3"])[:, None] * se
    return theta[:, 0], theta[:, 1:]


def matric(p):
    layer = (p["thetas3"], p["vg_n3"], p["theta_r3"], p["vg_alpha3"])
    return {"layers": (layer, layer, layer), "psi50": settings.get("column.water_stress_psi50_m"), "shape": settings.get("column.water_stress_shape"), "compensation": settings.get("column.water_stress_compensation")}


def uptake(mode, p, t1, s, capped=False):
    """ETR de la couche 1 et de chaque tranche (mm), comme la colonne la calcule sous column.root_uptake = mode."""
    etp, root, lai = [f(DEMAND_MM / 1000.0)], [f(ROOT_M)], [f(LAI)]
    des, coef = f(settings.get("column.etr_des")), f(settings.get("column.etr_drying_coefficient"))
    mat = matric(p)
    if mode == "layers":
        t2, t3 = ds.layers_from_slices(s, p["z2"], p["z3"])
        e1, e2, e3 = calcule_etr(t1, t2, t3, etp, root, lai, None, None, None, p["z1"], p["z2"], p["z3"], des, coef, matric=mat, capped_by_demand=capped)
        w2, w3, _ = ds.overlap_weights(p["z2"], p["z3"], N)
        return e1 * 1000.0, (e2 * 1000.0)[:, None] * w2 / p["z2"][:, None] + (e3 * 1000.0)[:, None] * w3 / p["z3"][:, None]
    law = ds.SliceLaw(settings.get("column.slice_retention"), p["thetas3"], p["theta_r3"], p["vg_alpha3"], p["vg_n3"], p["ks3"], settings.get("column.slice_air_entry_m"), settings.get("column.slice_specific_storage_per_m"))
    psi = law.psi(s)
    log_psi = torch.cat([log_suction_vg(t1, *mat["layers"][0])[:, None], torch.log(torch.clamp(psi, min=torch.finfo(D).tiny))], dim=1)
    tops, bottoms = compartment_bounds(p["z1"], p["z2"], p["z3"], N)
    e = root_zone_uptake(log_psi, tops, bottoms, etp, root, lai, des, coef, mat["psi50"], mat["shape"], mat["compensation"], settings.get("column.root_distribution_beta"), capped_by_demand=capped) * 1000.0
    return e[:, 0], e[:, 1:]


def drought(mode, texture, depth_m=WATER_TABLE_M, days=DAYS):
    """ETR journalière (mm) d'une sécheresse sans pluie à demande constante."""
    p = params(texture)
    t1, s = equilibrium(p, depth_m)
    model = ds.DeepSliceSoil(N, 64)
    out = []
    with torch.no_grad():
        for _ in range(days):
            e1, es = uptake(mode, p, t1, s)
            out.append(float(e1 + es.sum(1)))
            _, _, _, _, t1, s, _ = model(t1, s, f(0.0), f(DEMAND_MM), f(0.0), f(0.0), p, e1, es)
    return torch.tensor(out, dtype=D)


def test_default_is_the_layer_uptake():
    assert settings.get("column.root_uptake") == "layers"


def test_root_fractions_follow_jackson_and_sum_to_one():
    """Y(d) = 1 − beta^d (d en cm) tronquée à la profondeur racinaire : 95 % des racines au-dessus de 87 cm pour beta = 0,966 et une racine profonde, rien sous la profondeur racinaire."""
    tops = torch.tensor([[0.0, 0.15, 0.87, 1.5]], dtype=D)
    bottoms = torch.tensor([[0.15, 0.87, 1.5, 9.0]], dtype=D)
    r = root_fractions(tops, bottoms, f(9.0), 0.966)
    assert float(r.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(r[0, :2].sum()) == pytest.approx(0.95, abs=0.005)
    r = root_fractions(tops, bottoms, f(1.2), 0.966)
    assert float(r.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(r[0, 3]) == 0.0 and float(r[0, 2]) > 0.0


@pytest.mark.parametrize("texture", ["sandy_loam", "loam", "silt_loam", "clay"])
def test_transpiration_falls_when_the_root_zone_dries(monkeypatch, texture):
    """Sécheresse de 120 jours, nappe à 4 m, racines à 1,5 m : sous root_zone, l'ETR cumulée reste sous 75 % de la demande et l'ETR du jour 120 sous la moitié de la demande. Sous layers, l'ETR tenait à la demande (mesuré au même banc, registre R699)."""
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", "van_genuchten_ippisch")
    monkeypatch.setenv("MEANDRE_PRELEVEMENT_RACINAIRE", "root_zone")
    etr = drought(settings.get("column.root_uptake"), texture)
    demand = DEMAND_MM * DAYS
    print(f"{texture} : ETR cumulee {float(etr.sum()):.0f} mm sur {demand:.0f}, ETR/ETP jour 30 {float(etr[29]) / DEMAND_MM:.2f}, jour 60 {float(etr[59]) / DEMAND_MM:.2f}, jour 120 {float(etr[-1]) / DEMAND_MM:.2f}")
    assert float(etr.sum()) < 0.75 * demand
    assert float(etr[-1]) < 0.5 * DEMAND_MM


def test_roots_in_the_saturated_zone_keep_transpiring(monkeypatch):
    """Nappe à 0,5 m, au-dessus du bas des racines de 1,5 m : la zone racinaire reste humide et l'ETR suit la demande (pas de réduction par manque d'oxygène dans cette loi)."""
    monkeypatch.setenv("MEANDRE_TRANCHES_RETENTION", "van_genuchten_ippisch")
    etr = drought("root_zone", "loam", depth_m=0.5, days=1)
    assert float(etr[0]) > 0.9 * DEMAND_MM


def test_etr_never_exceeds_the_demand_when_capped(monkeypatch):
    """Sol de surface sec et sol profond humide, indice foliaire 5, compensation de Jarvis presque complète : le clone évapore plus que la demande (jusqu'à 1,045 fois) ; sous column.etr_capped_by_demand, au plus la demande, dans les deux modes."""
    monkeypatch.setenv("MEANDRE_STRESS_COMPENSATION", "0.05")
    p = params("loam")
    t1, s = equilibrium(p, 0.5)
    t1 = p["theta_r3"] + 0.001
    e1, es = uptake("layers", p, t1, s)
    assert float(e1 + es.sum(1)) > 1.03 * DEMAND_MM
    for mode in ("layers", "root_zone"):
        e1, es = uptake(mode, p, t1, s, capped=True)
        assert float(e1 + es.sum(1)) <= DEMAND_MM * (1.0 + 1e-12)
        assert float(e1 + es.sum(1)) > 0.95 * DEMAND_MM
