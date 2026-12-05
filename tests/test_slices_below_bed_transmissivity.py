"""Transmissivité de la zone saturée sous le lit (`column.slice_transmissivity_below_bed`, 2026-12-04).

Dupuit-Forchheimer : la charge de la nappe au-dessus de la rivière, h, met en mouvement l'eau sur toute l'épaisseur saturée, D sous le lit comprise : q = 2 f K_s h (h + D) / L² (Hooghoudt 1940). Sans le réglage, seule l'épaisseur h conduit, q = 2 f K_s h² / L², et la décrue d'étiage est trop lente.
"""
import math

import pytest

from tests.test_slices_audit import D, FIX_GRADIENT, FIX_LAW, N, STORAGE_FIX, T, _recipe, _set, hydrostatic, params, run, storage_mm  # noqa: F401

ON = FIX_LAW | FIX_GRADIENT | {"MEANDRE_TRANCHES_EMMAGASINEMENT": STORAGE_FIX, "MEANDRE_TRANCHES_SOUS_LIT": 1}
OFF = {k: v for k, v in ON.items() if k != "MEANDRE_TRANCHES_SOUS_LIT"}


def first_day(monkeypatch, env, case, z_wt):
    _set(monkeypatch, env)
    p = params([case])
    t1, s = hydrostatic(p, T([z_wt]))
    return float(run(p, t1, s, 1)[1])


def test_flow_is_hooghoudt(monkeypatch):
    """Nappe au repos à 0,5 m, lit à 2 m, profil de 9 m : h = 1,5 m et D = 7 m, l'écoulement vaut 2 K_s h (h + D) / L²."""
    q = first_day(monkeypatch, ON, dict(tex="loam", bed=2.0, factor=1.0), 0.5)
    assert q == pytest.approx(2.0 * 0.25 * 1.5 * 8.5 / 241.0 ** 2 * 1000.0, rel=0.05)


def test_no_flow_below_the_bed(monkeypatch):
    """Nappe sous le lit : aucune charge, donc aucun écoulement, même si tout le profil sous le lit est saturé."""
    assert first_day(monkeypatch, ON, dict(tex="loam", bed=0.8), 1.2) == 0.0


def rates(monkeypatch, env):
    """Taux de baisse relatif par jour de l'écoulement, nappe haute puis nappe basse (30e et 200e jours)."""
    _set(monkeypatch, env)
    p = params([dict(tex="sandy_loam", bed=2.0, factor=100.0)])
    t1, s = hydrostatic(p, T([0.5]))
    q = []
    for _ in range(200):
        _, last, t1, s = run(p, t1, s, 1)
        q.append(float(last))
    return [math.log(q[t - 10] / q[t]) / 10.0 for t in (30, 199)]


def test_low_flow_recession_is_exponential(monkeypatch):
    """Nappe basse, le terme linéaire domine : la décrue est exponentielle et non hyperbolique."""
    on = rates(monkeypatch, ON)
    monkeypatch.delenv("MEANDRE_TRANCHES_SOUS_LIT")
    off = rates(monkeypatch, OFF)
    print(f"taux de baisse par jour, 30e et 200e jours : avec l'épaisseur sous le lit {on}, sans {off}")
    assert off[1] < 0.35 * off[0]
    assert on[1] > 0.6 * on[0]
    assert on[1] > 3.0 * off[1]


@pytest.mark.parametrize("tex", ["sandy_loam", "loam", "clay"])
def test_balance_closes(monkeypatch, tex):
    _set(monkeypatch, ON)
    p = params([dict(tex=tex, bed=2.0)])
    t1, s = hydrostatic(p, T([1.0]))
    w0, total, rain = storage_mm(p, t1, s), 0.0, [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0] * 4
    for r in rain:
        out, _, t1, s = run(p, t1, s, 1, rain=r)
        total = total + out
    assert abs(float(w0 + sum(rain) - storage_mm(p, t1, s) - total)) < 1e-5
