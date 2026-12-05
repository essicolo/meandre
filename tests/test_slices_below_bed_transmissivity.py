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


def test_low_flow_is_nearly_proportional_to_the_head(monkeypatch):
    """Charge divisée par cinq (1,5 m à 0,3 m) : l'écoulement suit h (h + D) avec le réglage, presque proportionnel à h, donc décrue exponentielle, et h² sans lui."""
    case = dict(tex="loam", bed=2.0, factor=1.0)
    on = first_day(monkeypatch, ON, case, 1.7) / first_day(monkeypatch, ON, case, 0.5)
    monkeypatch.delenv("MEANDRE_TRANCHES_SOUS_LIT")
    off = first_day(monkeypatch, OFF, case, 1.7) / first_day(monkeypatch, OFF, case, 0.5)
    print(f"ecoulement a 0,3 m de charge sur ecoulement a 1,5 m : avec {on:.3f}, sans {off:.3f}")
    assert on == pytest.approx(0.3 * 7.3 / (1.5 * 8.5), rel=0.1)
    assert off < 0.06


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


def test_decaying_conductivity(monkeypatch):
    """K décroissante, e = 2 m : écoulement 2 K_s h T / L², T = e (exp(−d_nappe / e) − exp(−d_bas / e)) ; e très grand redonne la conductivité uniforme."""
    _set(monkeypatch, ON)
    q = []
    for e in (2.0, 1e5, None):
        p = params([dict(tex="loam", bed=2.0, factor=1.0)])
        if e is not None:
            p["conductivity_decay_length_m"] = T([e])
        t1, s = hydrostatic(p, T([0.5]))
        q.append(float(run(p, t1, s, 1)[1]))
    transmissivity = 2.0 * (math.exp(-(0.5 - 0.15) / 2.0) - math.exp(-(9.0 - 0.15) / 2.0))
    assert q[0] == pytest.approx(2.0 * 0.25 * 1.5 * transmissivity / 241.0 ** 2 * 1000.0, rel=0.05)
    assert q[1] == pytest.approx(q[2], rel=1e-3)


def test_decaying_conductivity_balance(monkeypatch):
    _set(monkeypatch, ON)
    p = params([dict(tex=t, bed=2.0) for t in ("sandy_loam", "loam", "clay")])
    p["conductivity_decay_length_m"] = T([0.3, 1.0, 3.0])
    t1, s = hydrostatic(p, T([1.0, 1.0, 1.0]))
    w0, total, rain = storage_mm(p, t1, s), 0.0, [0.0, 25.0, 60.0, 0.0, 3.0, 0.0, 0.0, 12.0] * 2
    for r in rain:
        out, _, t1, s = run(p, t1, s, 1, rain=r)
        total = total + out
    assert float((w0 + sum(rain) - storage_mm(p, t1, s) - total).abs().max()) < 1e-5
