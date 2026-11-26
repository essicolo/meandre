"""Stress hydrique en potentiel matriciel (column.water_stress = "matric").

Loi continue en S de van Genuchten (1987), alpha(psi) = 1 / (1 + (psi / psi50)^p), psi tiré de la courbe de van Genuchten de chaque couche, transpiration répartie selon la part racinaire de chaque couche fois son facteur, avec compensation (Jarvis 1989). Aucun seuil de capacité au champ ni de point de flétrissement dans la loi.

Les trois sols sont construits comme dans le modèle : porosité, capacité au champ et point de flétrissement de Rawls et al. (1982), n dans la plage du champ spatial (1,3 à 2,7 ; le n du sable de Carsel et Parrish, 2,68, rend la courbe dégénérée : theta_r collé au point de flétrissement), teneur résiduelle et alpha tels que la courbe passe par les deux points (`vg_through`).
"""
import math

import torch

from meandre.hydrotel.bv3c2 import PSI_FC_M, PSI_WP_M, vg_through
from meandre.hydrotel.et import calcule_etr, log_suction_vg, matric_stress
from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.utils import settings

# (porosité, capacité au champ, point de flétrissement, n de van Genuchten)
SOILS = {"sable": (0.437, 0.091, 0.033, 1.5), "loam": (0.463, 0.270, 0.117, 1.56), "argile": (0.475, 0.396, 0.272, 1.3)}
DZ = (0.15, 0.45, 0.6)


def _layer(soil):
    ths, fc, wp, n = (torch.tensor([v], dtype=torch.float64) for v in soil)
    thr, a = vg_through(ths, fc, wp, n)
    return ths, n, thr, a


def _matric(layer):
    return {"layers": (layer, layer, layer), "psi50": float(settings.get("column.water_stress_psi50_m")), "shape": float(settings.get("column.water_stress_shape")), "compensation": float(settings.get("column.water_stress_compensation"))}


def _theta_at(psi, layer):
    ths, n, thr, a = layer
    m = 1.0 - 1.0 / n
    return thr + (ths - thr) * (1.0 + (a * psi) ** n) ** (-m)


def _etr(theta, matric, etp_mm=5.0, root=0.9, lai=4.0):
    t = lambda v: torch.tensor([v], dtype=torch.float64)
    th1, th2, th3 = theta
    return calcule_etr(th1, th2, th3, [t(etp_mm / 1000.0)], [t(root)], [t(lai)], t(0.30), t(0.10), t(4.5), DZ[0], DZ[1], DZ[2], 0.6, 1.0, matric=matric)


def test_default_is_available_water():
    assert settings.get("column.water_stress") == "available_water"
    assert settings.SCHEMA["column.water_stress"].default == "available_water"


def test_default_etr_unchanged_to_the_bit():
    t = lambda v: torch.tensor(v, dtype=torch.float64)
    args = (t([0.21, 0.32]), t([0.25, 0.15]), t([0.30, 0.28]), [t([0.004, 0.002])], [t([0.8, 1.3])], [t([3.0, 1.0])], t([0.30, 0.33]), t([0.10, 0.12]), t([4.5, 4.5]), 0.15, 0.45, 0.6, 0.6, 1.0)
    legacy = calcule_etr(*args)
    explicit = calcule_etr(*args, matric=None)
    for a, b in zip(legacy, explicit):
        assert torch.equal(a, b)


def test_default_column_does_not_pass_matric():
    case = synthetic_case()
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    sp = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    _, _, et = model.vertical_column.params_from_nerf(sp, case["territorial"], case["node_coords"])
    assert "matric" not in et


def test_matric_column_reads_van_genuchten_layers():
    case = synthetic_case()
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    sp = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    settings.override("column.retention", "van_genuchten", force=True)
    settings.override("column.water_stress", "matric", force=True)
    _, soil, et = model.vertical_column.params_from_nerf(sp, case["territorial"], case["node_coords"])
    layers = et["matric"]["layers"]
    assert len(layers) == 3
    for i, (ths, n, thr, a) in enumerate(layers, start=1):
        torch.testing.assert_close(thr, soil[f"theta_r{i}"])
        torch.testing.assert_close(a, soil[f"vg_alpha{i}"])
        torch.testing.assert_close(n, soil[f"vg_n{i}"])
    torch.testing.assert_close(layers[0][0], sp.porosity_1)


def test_matric_requires_van_genuchten():
    case = synthetic_case()
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    sp = model.spatial_encoder(case["node_coords"], case["territorial"].to_tensor())
    settings.override("column.water_stress", "matric", force=True)
    try:
        model.vertical_column.params_from_nerf(sp, case["territorial"], case["node_coords"])
    except ValueError:
        return
    raise AssertionError("le stress matriciel doit exiger la courbe de van Genuchten")


def test_stress_is_a_continuous_s_curve():
    psi50 = float(settings.get("column.water_stress_psi50_m"))
    shape = float(settings.get("column.water_stress_shape"))
    psi = torch.logspace(-1, 4, 500, dtype=torch.float64, requires_grad=True)
    a = matric_stress(torch.log(psi), psi50, shape)
    assert torch.all(a > 0) and torch.all(a < 1)
    assert torch.all(a[1:] < a[:-1])
    assert float((a[:-1] - a[1:]).detach().max()) < 0.02
    torch.testing.assert_close(matric_stress(torch.tensor([math.log(psi50)], dtype=torch.float64), psi50, shape), torch.tensor([0.5], dtype=torch.float64))
    grad, = torch.autograd.grad(a.sum(), psi)
    assert torch.all(torch.isfinite(grad)) and torch.all(grad < 0)


def test_suction_matches_the_curve_at_both_anchor_points():
    for soil in SOILS.values():
        layer = _layer(soil)
        ths, fc, wp, n = soil
        for theta, psi in ((fc, PSI_FC_M), (wp, PSI_WP_M)):
            got = torch.exp(log_suction_vg(torch.tensor([theta], dtype=torch.float64), *layer))
            assert abs(got.item() / psi - 1.0) < 1e-3


def test_sixty_day_drought_on_three_soils():
    """Sécheresse de 60 jours sans pluie, ETP 5 mm/j, départ à la capacité au champ : ETR/ETP décroît chaque jour et continûment avec la succion, ETR <= ETP, la transpiration ne s'annule pas au point de flétrissement (aucune porte), aucune couche sous theta_r."""
    for name, soil in SOILS.items():
        layer = _layer(soil)
        matric = _matric(layer)
        theta = [torch.tensor([soil[1]], dtype=torch.float64) for _ in range(3)]
        ratios, log_psis = [], []
        for _ in range(60):
            e1, e2, e3 = _etr(theta, matric)
            ratios.append(float((e1 + e2 + e3).item()) * 1000.0 / 5.0)
            log_psis.append([float(log_suction_vg(th, *layer).item()) for th in theta])
            theta = [th - e / d for th, e, d in zip(theta, (e1, e2, e3), DZ)]
            for th in theta:
                assert th.item() > layer[2].item(), name
        ratios, log_psis = torch.tensor(ratios, dtype=torch.float64), torch.tensor(log_psis, dtype=torch.float64)
        psis = log_psis[:, 1].exp()
        assert torch.all(ratios <= 1.0 + 1e-9), name
        assert torch.all(ratios[1:] < ratios[:-1]), name
        assert torch.all(log_psis[1:] > log_psis[:-1]), name
        # Continuité avec la succion : la baisse d'un jour est bornée par la somme des hausses de log-succion des couches, fois la pente maximale de la loi en S (p/4), amplifiée au plus par beta / omega_c pour la transpiration ; une porte donnerait une chute sans hausse comparable de la succion.
        shape, wc = matric["shape"], matric["compensation"]
        bound = shape / 4.0 * (1.0 + 1.1 / wc)
        slope = (ratios[:-1] - ratios[1:]) / (log_psis[1:] - log_psis[:-1]).sum(dim=1)
        assert float(slope.max()) < bound, name
        # Au point de flétrissement, la transpiration n'est pas nulle : la loi n'a pas de porte.
        crossing = (psis > PSI_WP_M).nonzero()
        if len(crossing):
            assert ratios[int(crossing[0])] > 0.2, name


def test_wet_layer_compensates_dry_layer():
    layer = _layer(SOILS["loam"])
    matric = _matric(layer)
    wet = _theta_at(PSI_FC_M, layer)
    dry = _theta_at(2000.0, layer)
    e_wet = _etr((wet, wet, wet), matric)
    e_dry1 = _etr((dry, wet, wet), matric)
    # Couche 1 sèche : elle cède sa part, les couches humides prélèvent davantage.
    assert e_dry1[1].item() > e_wet[1].item()
    assert e_dry1[2].item() > e_wet[2].item()
    # Compensation : la transpiration totale dépasse la part racinaire humide, sans retrouver le niveau sans stress.
    tp_wet = sum(e.item() for e in e_wet)
    tp_dry1 = sum(e.item() for e in e_dry1)
    assert tp_dry1 < tp_wet
    root_wet_share = (0.9 - DZ[0]) / 0.9
    assert tp_dry1 > root_wet_share * tp_wet


def test_gradient_reaches_retention_parameters():
    ths, n, thr, a = _layer(SOILS["loam"])
    alpha = a.clone().requires_grad_(True)
    layer = (ths, n, thr, alpha)
    matric = _matric(layer)
    theta = _theta_at(60.0, (ths, n, thr, a))
    out = sum(_etr((theta, theta, theta), matric))
    grad, = torch.autograd.grad(out.sum(), alpha)
    assert torch.isfinite(grad).all() and grad.item() != 0.0
