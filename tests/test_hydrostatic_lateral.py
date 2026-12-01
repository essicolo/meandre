"""Banc de la transmissivité d'équilibre hydrostatique (`column.lateral_transmissivity = "hydrostatic"`), écrit le 2026-11-25.

Motif : l'écoulement latéral de Dupuit était coupé net sous la capacité au champ (épaisseur saturée z (θ − θ_fc) / (θ_s − θ_fc), nulle en dessous), une porte sur une succion conventionnelle. Sous équilibre hydrostatique au-dessus d'une nappe perchée, la transmissivité T = ∫ K dy est continue en teneur en eau. Valeurs du tronçon GASP n°1802 (couche 3 : 1 m, porosité 0,371, capacité au champ 0,179, point de flétrissement 0,077, n = 2,01, K_sat 0,39 m/j).
"""
import numpy as np
import torch

from meandre.hydrotel.bv3c2 import vg_through
from meandre.utils import settings
from meandre.vertical import soil_processes as sp
from meandre.vertical.hydrostatic import interpolate, table

D = torch.float64


def _layer():
    f = lambda x: torch.tensor([x], dtype=D)
    thetas, fc, wp, n, ks, z = f(0.371), f(0.179), f(0.0765), f(2.01), f(0.39 / 24.0), f(1.0)
    theta_r, alpha = vg_through(thetas, fc, wp, n)
    return dict(z=z, thetas=thetas, theta_r=theta_r, alpha=alpha, n=n, ks=ks, fc=fc)


def _reference(lay, w):
    """Intégrales par la méthode des trapèzes sur 20 000 points."""
    z, ths, thr, a, n, ks = (float(lay[k]) for k in ("z", "thetas", "theta_r", "alpha", "n", "ks"))
    m = 1.0 - 1.0 / n
    y = np.linspace(0.0, z, 20001)
    s = np.clip(y - w, 0.0, None)
    se = (1.0 + (a * s) ** n) ** (-m)
    theta = thr + (ths - thr) * se
    k = ks * np.sqrt(se) * (1.0 - (1.0 - se ** (1.0 / m)) ** m) ** 2
    return np.trapezoid(theta, y) / z, np.trapezoid(k, y)


def test_default_is_the_field_capacity_threshold():
    assert settings.get("column.lateral_transmissivity") == "field_capacity"


def test_table_matches_a_fine_integration():
    lay = _layer()
    theta_bar, transmissivity, h = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
    assert torch.all(theta_bar[0, 1:] > theta_bar[0, :-1])
    assert float(theta_bar[0, -1]) == float(lay["thetas"]) or abs(float(theta_bar[0, -1]) - float(lay["thetas"])) < 1e-12
    assert abs(float(transmissivity[0, -1]) - float(lay["ks"] * lay["z"])) < 1e-12
    for w in (0.5, 0.0, -0.2, -2.0):
        tb, tt, _ = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
        ref_theta, ref_t = _reference(lay, w)
        got_t, got_h = interpolate(torch.tensor([ref_theta], dtype=D), tb, tt, _)
        assert abs(float(got_h) - max(w, 0.0)) < 0.03 * float(lay["z"])
        assert abs(float(got_t) - ref_t) <= 0.05 * ref_t + 1e-9


def _dupuit(theta, hydrostatic):
    lay = _layer()
    ctx = {"theta": theta, "theta_fc": lay["fc"].expand_as(theta), "thickness": lay["z"].expand_as(theta), "k_sat": lay["ks"].expand_as(theta), "sin_slope": torch.full_like(theta, 0.291), "porosity": lay["thetas"].expand_as(theta), "hillslope_length_m": torch.full_like(theta, 135.0), "hillslope_length_checked": True}
    if hydrostatic:
        n = theta.shape[0]
        tb, tt, hh = table(lay["z"], lay["thetas"], lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
        ctx["hydrostatic"] = (tb.expand(n, -1), tt.expand(n, -1), hh.expand(n, -1), lay["ks"].expand(n))
    return sp.base_dupuit(ctx, {"factor": 706.0})


def test_lateral_flow_has_no_threshold_and_matches_the_saturated_layer():
    theta = torch.linspace(0.12, 0.371, 400, dtype=D, requires_grad=True)
    q = _dupuit(theta, hydrostatic=True)
    old = _dupuit(theta.detach(), hydrostatic=False)
    # Sous la capacité au champ : l'ancienne loi est nulle, la nouvelle petite mais positive et croissante.
    below = theta.detach() < 0.179
    assert torch.all(old[below] == 0.0) and torch.all(q.detach()[below] > 0.0)
    assert torch.all(q.detach()[1:] >= q.detach()[:-1])
    # Couche saturée : même flux que l'ancienne loi (h = z, T = K_sat z).
    assert abs(float(q[-1]) - float(old[-1])) <= 0.02 * float(old[-1])
    # Dérivée finie et sans saut au passage de la capacité au champ.
    g, = torch.autograd.grad(q.sum(), theta)
    assert torch.isfinite(g).all()
    i = int(torch.searchsorted(theta.detach(), torch.tensor(0.179, dtype=D)))
    assert float(g[i + 1]) < 5.0 * float(g[i - 1]) + 1e-12


def test_table_gradient_is_finite_at_zero_suction():
    # Le sommet de la grille (nappe à la surface) a une succion nulle partout : 0^n et (1 − Se^(1/m))^m y avaient une dérivée infinie ou indéterminée, et l'entraînement jetait tous ses blocs (gradient non fini).
    for dt in (torch.float64, torch.float32):
        f = lambda x: torch.tensor([x], dtype=dt, requires_grad=True)
        ths, fc, wp, n, ks, z = f(0.371), f(0.179), f(0.0765), f(2.01), f(0.39 / 24.0), f(1.0)
        thr, alpha = vg_through(ths, fc, wp, n)
        tb, tt, hh = table(z, ths, thr, alpha, n, ks)
        t, h = interpolate(torch.tensor([0.30], dtype=dt), tb, tt, hh)
        grads = torch.autograd.grad((t + h + tb.sum() + tt.sum()).sum(), [ths, fc, n, ks])
        assert all(torch.isfinite(g).all() for g in grads)
        assert abs(float(tt[0, -1]) - float(ks * z)) <= 1e-6 * float(ks * z)


def test_table_is_recomputed_in_backward_with_identical_values_and_gradients():
    """Province : les intermédiaires de la quadrature ne sont plus gardés pour la rétropropagation (2,2 Go par couche) ; valeurs et gradients inchangés."""
    import meandre.vertical.hydrostatic as hs
    torch.manual_seed(0)
    n = 64
    leaves = lambda: [torch.rand(n, dtype=torch.float64).mul(s).add(o).requires_grad_(True) for s, o in ((0.5, 0.3), (0.1, 0.4), (0.05, 0.01), (2.0, 0.5), (1.0, 1.2), (0.01, 0.001))]
    a, b = leaves(), [t.detach().clone().requires_grad_(True) for t in leaves()]
    for x, y in zip(a, b):
        y.data.copy_(x.data)
    ref = hs._table(*a)
    new = hs.table(*b)
    for r, m in zip(ref, new):
        assert torch.equal(r, m)
    sum(o.sum() for o in ref).backward()
    sum(o.sum() for o in new).backward()
    for x, y in zip(a, b):
        assert torch.equal(x.grad, y.grad)
    saved = {"b": 0}
    def pack(t):
        saved["b"] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        hs.table(*[t.detach().clone().requires_grad_(True) for t in a])
    # Seuls les six arguments (n valeurs chacun) sont gardés, pas les (n, G, Q) de la quadrature.
    assert saved["b"] <= 6 * n * 8


def test_saturated_top_does_not_depend_on_the_last_segment(monkeypatch):
    """Couche saturee (R690, 2026-11-29) : la teneur en eau tombe sur le bord haut de la table, dont le dernier segment est tres etroit quand la frange capillaire occupe toute la zone non saturee. Sans le reglage, la derivee de T par rapport a la porosite passe par l'inverse de la largeur de ce segment ; avec, T et h sont ceux du sommet, K_s z et z, qui ne dependent pas de la porosite."""
    lay = _layer()
    ths = lay["thetas"].clone().requires_grad_(True)

    def grad_t(flag):
        monkeypatch.setenv("MEANDRE_HYDROSTATIQUE_HAUT_SATURE", "1" if flag else "0")
        tb, tt, hh = table(lay["z"], ths, lay["theta_r"], lay["alpha"], lay["n"], lay["ks"])
        t, h = interpolate(tb[:, -1].detach().clone(), tb, tt, hh)
        if not (t + h).requires_grad:
            return float(t), float(h), 0.0
        g, = torch.autograd.grad((t + h).sum(), ths, allow_unused=True)
        return float(t), float(h), 0.0 if g is None else float(g)

    t0, h0, g0 = grad_t(False)
    t1, h1, g1 = grad_t(True)
    assert abs(t0 - t1) <= 1e-12 and abs(h0 - h1) <= 1e-12
    assert abs(t1 - float(lay["ks"] * lay["z"])) <= 1e-9 and abs(h1 - float(lay["z"])) <= 1e-12
    assert g1 == 0.0 and abs(g0) > 1.0
