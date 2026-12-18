"""Création d'eau du sol à tranches sur les sables à forte conductivité (registre R704, 2026-12-02).

Motif (R702). La passe de 25 ans de la recette de l'audit au Saint-Laurent sud-ouest laisse −0,20 % au bilan de la colonne, concentrés sur deux groupes de tronçons sableux qui créent 12 à 17 % de leur pluie : des tronçons de montagne raides à lit sous le roc, et des tronçons plats à lit peu profond et milieu humide. Cause : le pas implicite des tranches (meandre/vertical/deep_slices.py, schéma de Newton) ne fait qu'une itération avant le pas différentiable final, qui part de l'itéré. Sur un sable de K_s 4 à 5 m/j, cet itéré est loin de la solution : la sortie latérale, nulle et de dérivée nulle sous le coude de l'épaisseur saturée, s'y annule, et le pas final met des tranches sous des pressions de centaines de mètres ou sous zéro. La cascade refoule la teneur négative vers le bas, et la tranche du bas, remise à zéro (`_cascade`, `cols[n - 1] = torch.clamp(cols[n - 1], min=0.0)`), crée l'eau qui lui manquait. `column.slices_newton_tolerance` itère jusqu'à la convergence.

Chaque banc isole une colonne aux géométries du groupe, réglages de la recette de l'audit, forçage fabriqué de 20 jours au départ humide (0,97 de la porosité), sable de Carsel et Parrish (1988). Une année entière coûte cinq minutes par colonne sur CPU : la fenêtre est celle où la création apparaît. Les géométries sont tirées au hasard dans les plages de chaque groupe et gardées à pleine précision : avec une itération, le pas est chaotique, et la même colonne arrondie au millième perd 2 à 12 % de sa pluie au lieu d'en créer ; le banc juge donc le bilan dans les deux sens.
"""
import numpy as np
import pytest

from meandre.run.water_balance import column_water_balance
from tests.column_balance_case import configure, default_forcing, simulate

N_DAYS = 20
WETNESS = 0.97
CLOSURE = 1e-4  # écart de bilan admis, en part de la précipitation
# Sable de Carsel et Parrish (1988) : theta_r, theta_s, alpha (1/m), n.
SAND = dict(porosity_1=0.43, porosity_3=0.43, vg_alpha_1=14.5, vg_n_1=2.68, vg_alpha_deep=14.5, vg_n_deep=2.68)
# Montagne : pente 10 %, versant 218 m, roc à 9,2 m, hauteur au-dessus du drainage 38,7 m (lit sous le roc), K_s 3,9 m/j, facteur de versant 2,4, forêt ; départ le 1er mai.
MOUNTAIN = dict(bedrock_m=9.165119623328678, hand_m=38.65681305536113, slope=0.09985069248531117, hillslope_m=217.60218026939432, area_physical_km2=309.12823714235, f_forest=0.9, f_agriculture=0.0, theta_r=0.045, fields=dict(SAND, K_sat_1=3.9151879213354226, K_sat_3=3.9151879213354226, hillslope_factor=2.3698406601113304), coords=(-68.0, 47.5))
# Plat : pente 0,7 %, versant 153 m, roc à 8,7 m, lit à 1,5 m, milieu humide de 0,85 km² sur 2 km², K_s 5,1 m/j, facteur de versant 686 ; départ le 31 mai.
FLAT = dict(bedrock_m=8.658412079580572, hand_m=0.9375356311771477, slope=0.007232842321427225, hillslope_m=152.77516394751197, area_physical_km2=7.862427955055124, f_forest=0.4, f_agriculture=0.2, wetland_km2=0.852513385716773, theta_r=0.045, fields=dict(SAND, K_sat_1=5.081603377600868, K_sat_3=5.081603377600868, hillslope_factor=685.8225122801718), coords=(-58.7, 52.15))
CASES = {"montagne": (MOUNTAIN, 120), "plat": (FLAT, 150)}
# Recette d'avant le correctif : une iteration de Newton, sans arret sur la convergence.
ONE_ITERATION = {"column.slices_newton_iterations": 1, "column.slices_newton_tolerance": None}


def _relative_error(tmp_path, case, start, off=None):
    from meandre.utils import settings

    doc = configure(tmp_path, off=off, reaches=[case])
    try:
        model, precipitation, diag = simulate(doc, N_DAYS, reaches=[case], forcing=default_forcing(N_DAYS, 1, dry_summer=True, start_day=start), start_day=start, theta_init_frac=WETNESS)
    finally:
        settings._configured.clear()
    soil = {k: v for k, v in model.vertical_column._static["soil"].items() if k in ("z1", "z2", "z3", "fsa")}
    terms = column_water_balance(diag, soil, precipitation)
    return float(terms["erreur"][0] / terms["precipitation"][0])


def test_recipe_iterates_newton_to_convergence():
    from tests.column_balance_case import RECIPE
    import tomllib

    column = tomllib.loads(RECIPE.read_text(encoding="utf-8"))["column"]
    assert column["slices_saturation_scheme"] == "newton"
    assert column["slices_newton_tolerance"] <= 1e-6 and column["slices_newton_iterations"] >= 4


def test_default_keeps_a_fixed_iteration_count():
    from meandre.utils import settings

    assert settings.SCHEMA["column.slices_newton_tolerance"].default is None


# Le cas plat crée toujours de l'eau avec une itération (−1,2 % de la pluie mesuré) ; le cas montagne ferme le bilan depuis les changements de tranches postérieurs au banc (écart relatif 2,9e-5 mesuré), il est donc un cas ordinaire qui passe.
@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.xfail(strict=True, reason="une iteration de Newton : la tranche du bas, remise a zero, cree de l'eau"))
    if name == "plat" else pytest.param(name)
    for name in sorted(CASES)
])
def test_one_newton_iteration_creates_water(tmp_path, name):
    case, start = CASES[name]
    assert abs(_relative_error(tmp_path, case, start, off=ONE_ITERATION)) < CLOSURE


@pytest.mark.parametrize("name", sorted(CASES))
def test_converged_newton_closes_the_balance(tmp_path, name):
    case, start = CASES[name]
    assert abs(_relative_error(tmp_path, case, start)) < CLOSURE
