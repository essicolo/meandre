"""Banc des sorties implicites du sol (`column.implicit_outflows`), écrit le 2026-11-25.

Motif : le schéma semi-implicite du sol ne linéarise que les échanges de Darcy entre couches, et le critère de Courant ne surveille que les couches 1 et 2. Un jour sans apport, la couche 3 avance d'une journée entière en un seul sous-pas. Sur le tronçon GASP n°1802 (pente 0,304, versant de 135 m, facteur de versant 706, K_sat de la couche 3 de 0,39 m/j), le taux de vidange de Dupuit au-dessus de la capacité au champ vaut environ trois par jour : la teneur en eau dépasse la capacité au champ, la sortie s'éteint, et la dérivée d'un jour au suivant vaut −1,9, qui croît géométriquement le long d'un bloc d'entraînement. Le réglage ajoute la dérivée des sorties propres à chaque couche à la jacobienne, et compte ces sorties au point linéarisé pour garder le bilan fermé.
"""
import torch

import meandre.hydrotel.bv3c2 as bv
from meandre.vertical import soil_processes as sp

_ENV = "MEANDRE_SOL_SORTIES_IMPLICITES"


def _f(x):
    return torch.full((1,), float(x), dtype=torch.float64)


def _params():
    """Valeurs du champ du modèle du 21 novembre au tronçon GASP n°1802 (indice provincial 9156)."""
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.304)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(torch.float64).reshape(-1).clone()
    p.update(ks1=_f(0.1935 / 24), ks2=_f(0.3034 / 24), ks3=_f(0.3928 / 24), thetas1=_f(0.3759), thetas2=_f(0.3759), thetas3=_f(0.3711), z2=_f(0.8906), z3=_f(0.9962))
    p.update(thetacc2=_f(0.2563), thetapf2=_f(0.1083), thetacc3=_f(0.1791), thetapf3=_f(0.0765))
    p["hillslope_length_m"] = _f(135.0)
    p["hillslope_length_checked"] = True
    p["soil_profile"] = sp.SoilProfile(processes=(sp.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": 706.0}),))
    return p


def _dry_days(n_days, dt_h=24.0, with_grad=False):
    """Journées sans apport sous 25 mm de neige ; rend la teneur en eau de la couche 3 chaque jour, l'écoulement hypodermique cumulé (mm), le bilan (mm) et les dérivées journalières."""
    saved = bv.DT_H
    bv.DT_H = dt_h
    try:
        m = bv.BV3C2Clone(n_substep=64)
        m.semi_implicite = True
        p = _params()
        t = [_f(0.2626), _f(0.2496), _f(0.1801)]
        z = [p["z1"], p["z2"], p["z3"]]
        stock0 = sum(float(z[i] * t[i]) for i in range(3))
        hyp = base = ruis = et = 0.0
        series, derivatives = [], []
        steps = int(round(24.0 / dt_h))
        for _ in range(n_days):
            t3_in = t[2].clone().requires_grad_(with_grad)
            t = [t[0], t[1], t3_in]
            for _ in range(steps):
                etp = 0.03 * dt_h / 24.0
                out = m(t[0], t[1], t[2], _f(0.0), _f(etp), _f(0.0), _f(25.0), p)
                t = list(out[4])
                ruis += float(out[0]); hyp += float(out[1]); base += float(out[2])
                et += etp
            if with_grad:
                g, = torch.autograd.grad(t[2].sum(), t3_in)
                derivatives.append(float(g))
            t = [x.detach() for x in t]
            series.append(float(t[2]))
        stock1 = sum(float(z[i] * t[i]) for i in range(3))
        # fsa pondère les sorties du sol ; le stock est celui de la fraction sol.
        fsa = float(p["fsa"])
        balance_mm = (stock0 - stock1) * 1000.0 * fsa - hyp - base - (ruis - 0.0) - et * fsa
        return series, hyp, balance_mm, derivatives
    finally:
        bv.DT_H = saved


def test_explicit_outflow_oscillates_on_dry_days(monkeypatch):
    """Le défaut que le réglage corrige : la couche 3 passe d'un côté à l'autre de la capacité au champ."""
    monkeypatch.delenv(_ENV, raising=False)
    series, _, _, derivatives = _dry_days(10, with_grad=True)
    fc = 0.1791
    crossings = sum((a - fc) * (b - fc) < 0 for a, b in zip(series, series[1:]))
    assert min(derivatives) < -1.0 and crossings >= 2


def test_implicit_outflows_drain_monotonically_and_match_the_reference(monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    series, hyp, balance_mm, derivatives = _dry_days(10, with_grad=True)
    # Dérivée d'un jour au suivant entre 0 et 1 : la couche se vide vers la capacité au champ sans la dépasser.
    assert all(0.0 <= g <= 1.0 for g in derivatives), derivatives
    assert all(b <= a for a, b in zip(series[1:], series[2:])), series
    assert abs(balance_mm) < 1e-6, balance_mm
    monkeypatch.delenv(_ENV)
    ref_series, ref_hyp, _, _ = _dry_days(10, dt_h=0.25)
    assert max(abs(a - b) for a, b in zip(series, ref_series)) < 2e-4
    assert abs(hyp - ref_hyp) / ref_hyp < 0.05, (hyp, ref_hyp)
