"""Banc de la dérivée de la profondeur de gel (`column.frost_freezing_range_c`), écrit le 2026-11-25.

Motif : la profondeur de gel est interpolée entre les deux nœuds qui encadrent le seuil, f = (s − Tb) / (Tb1 − Tb). Sa dérivée vaut jusqu'à 1 / (Tb1 − Tb) par degré et n'est pas bornée quand le profil devient isotherme autour du seuil, ce qui arrive en début d'hiver. Sur la province, la sonde de l'énergie de fonte recevait en décembre, autour de 0 °C, un gradient par jour-tronçon un million de fois celui du printemps, de signe alterné d'une classe de température à la voisine. Une plage de congélation r borne l'écart par le bas : la dérivée ne dépasse plus Δz / r.
"""
import torch

from meandre.hydrotel.frost import Rankinen


def _profile(gap):
    """Deux tronçons ; nœud 1 juste sous le seuil, nœud 2 juste au-dessus, écart total gap (°C)."""
    fr = Rankinen()
    s = fr.seuil_gel
    t = torch.tensor([[-5.0, s - gap / 2, s + gap / 2, 2.0, 3.0], [-5.0, s - 0.3, s + 0.4, 2.0, 3.0]], dtype=torch.float64, requires_grad=True)
    return fr, t


def test_default_reproduces_the_clone(monkeypatch):
    monkeypatch.delenv("MEANDRE_GEL_PLAGE", raising=False)
    fr, t = _profile(0.2)
    got = fr._frost_depth_cm(t, torch.zeros(2, dtype=torch.float64))
    s, dz = fr.seuil_gel, fr.dz
    expected = torch.stack([(s - t[i, 1]) * dz / (t[i, 2] - t[i, 1] + 1e-12) + dz for i in range(2)]) * 100.0
    assert torch.equal(got, expected)


def test_derivative_is_bounded_by_the_freezing_range(monkeypatch):
    monkeypatch.setenv("MEANDRE_GEL_PLAGE", "0.1")
    fr, t = _profile(1e-6)
    depth = fr._frost_depth_cm(t, torch.zeros(2, dtype=torch.float64))
    g, = torch.autograd.grad(depth.sum(), t)
    bound_cm_per_degree = fr.dz / 0.1 * 100.0
    assert float(g[0].abs().max()) <= bound_cm_per_degree * (1 + 1e-9), f"dérivée {float(g[0].abs().max()):.3g} cm/°C, borne {bound_cm_per_degree:.3g}"
    # Le front reste dans l'intervalle qui l'encadre, et un profil franc n'est pas touché.
    assert fr.dz * 100.0 <= float(depth[0]) <= 2 * fr.dz * 100.0
    monkeypatch.delenv("MEANDRE_GEL_PLAGE")
    assert torch.equal(depth[1], fr._frost_depth_cm(t, torch.zeros(2, dtype=torch.float64))[1])
