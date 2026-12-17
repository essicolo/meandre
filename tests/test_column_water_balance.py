"""Bilan d'eau de la colonne tel que le calcule le pilote (ETL_BILAN=1), sur un cas fabriqué avec les correctifs de l'audit du 2026-12-01 (2026-12-01).

Motif : passe sans entraînement de la recette de l'audit au Saint-Laurent sud-ouest, erreur de −52 mm sur 30 722 mm de précipitation (−0,17 %), contre −13 mm avant les correctifs. Le bilan du pilote comptait l'eau du sol 1000 θ z par unité de surface de SOL, alors que tous ses flux (ETR, production, prélèvement) et ses autres stocks sont des hauteurs sur l'aire du tronçon : son erreur contenait −(1 − fsa) ΔS_sol. Il comptait aussi les flux du premier jour, dont la variation de stock lui échappe (le premier état enregistré est celui de la fin de ce jour).
"""
import numpy as np
import pytest

from meandre.run.water_balance import column_water_balance
from tests.column_balance_case import GW_M3S, configure, simulate

N_DAYS = 50  # 120 jours dépassaient la minute depuis que Newton itère jusqu'à la convergence (R704)
# Écart de bilan admis, en part de la précipitation de chaque tronçon : le pilote juge fermé sous 0,1 %, le cas fabriqué ferme à 1e-4 près.
CLOSURE = 1e-4


@pytest.fixture(scope="module")
def audit_run(tmp_path_factory):
    from meandre.utils import settings

    doc = configure(tmp_path_factory.mktemp("balance"))
    model, precipitation, diag = simulate(doc, N_DAYS)
    soil = {k: v.detach().clone() for k, v in model.vertical_column._static["soil"].items() if k in ("z1", "z2", "z3", "fsa")}
    settings._configured.clear()
    return soil, precipitation, diag


def test_case_exercises_every_term(audit_run):
    soil, precipitation, diag = audit_run
    fsa = soil["fsa"].numpy()
    assert fsa.min() < 0.8 and fsa.max() == 1.0
    assert float(diag.etr_mh.sum()) > 0.0
    assert float(diag.frost_depth_cm.max()) > 5.0
    assert float(diag.swe.max()) > 20.0
    assert np.count_nonzero(diag.gw_withdrawal.sum(0).numpy()) == np.count_nonzero(GW_M3S)


def test_column_balance_closes_on_the_reach_area(audit_run):
    soil, precipitation, diag = audit_run
    terms = column_water_balance(diag, soil, precipitation)
    relative = terms["erreur"] / terms["precipitation"]
    assert np.abs(relative).max() < CLOSURE, f"erreur de bilan par tronçon (mm) : {np.round(terms['erreur'], 3)}"


def test_reach_loses_the_imposed_withdrawal(audit_run):
    """Le prélèvement compté au bilan est celui imposé, en hauteur sur l'aire locale du tronçon (2 km²) : m³/s × 86,4 / km² par jour."""
    soil, precipitation, diag = audit_run
    imposed = -np.asarray(GW_M3S) * 86.4 / 2.0 * (N_DAYS - 1)
    terms = column_water_balance(diag, soil, precipitation)
    assert np.allclose(terms["prelevement nappe"], imposed, rtol=1e-5, atol=1e-6)
