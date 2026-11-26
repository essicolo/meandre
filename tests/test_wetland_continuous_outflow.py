"""Sortie continue du milieu humide isolé (`wetland.outflow_law = "continuous"`), écrit le 2026-11-25.

Motif (relevé par la relecture de Codex, vérifié dans `meandre/hydrotel/wetland.py`) : sous le volume maximal, le milieu humide rend (V − V_normal) / c_prod ; au-dessus, seulement V − V_max. Avec c_prod = 10 jours, la sortie chute d'un coup au passage du maximum : plus d'eau donne moins de débit. Loi continue : surverse max(V − V_max, 0), puis drainage du reste au-dessus du niveau normal sur c_prod.
"""
import torch

from meandre.hydrotel.wetland import calcul_milieu_humide_isole, wetland_geom_vec
from meandre.utils import settings

D = torch.float64


def _step(monkeypatch, law, volumes):
    if law is None:
        monkeypatch.delenv("MEANDRE_MH_SORTIE", raising=False)
    else:
        monkeypatch.setenv("MEANDRE_MH_SORTIE", law)
    n = volumes.shape[0]
    f = lambda x: torch.full((n,), float(x), dtype=D)
    A, B, wetnvol, wetmxvol = wetland_geom_vec(f(0.5), f(0.3), f(0.8), f(0.2))
    out = calcul_milieu_humide_isole(volumes, f(0.0), f(0.0), f(0.0), f(100.0), f(0.1), A, B, wetnvol, wetmxvol, f(0.0), f(0.6), f(10.0))
    return out, float(wetnvol[0]), float(wetmxvol[0])


def test_default_is_hydrotel():
    assert settings.get("wetland.outflow_law") == "hydrotel"


def test_hydrotel_law_drops_at_the_maximum(monkeypatch):
    _, vn, vm = _step(monkeypatch, None, torch.tensor([1.0], dtype=D))
    v = torch.tensor([vm * 0.999, vm * 1.001], dtype=D)
    out, _, _ = _step(monkeypatch, None, v)
    assert out[3][1] < out[3][0]


def test_continuous_law_is_monotone_and_matches_below_the_maximum(monkeypatch):
    _, vn, vm = _step(monkeypatch, None, torch.tensor([1.0], dtype=D))
    v = torch.linspace(vn * 0.5, vm * 1.5, 200, dtype=D)
    ref, _, _ = _step(monkeypatch, None, v)
    got, _, _ = _step(monkeypatch, "continuous", v)
    q = got[3]
    assert torch.all(q[1:] >= q[:-1] - 1e-9)
    below = v <= vm
    assert torch.allclose(q[below], ref[3][below])
    # Bilan : volume final + sortie = volume initial (pas d'apport, d'évaporation ni d'infiltration).
    assert torch.allclose(got[0] + q, v)
