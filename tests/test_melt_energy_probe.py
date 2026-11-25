"""Banc de la sonde de l'énergie de fonte (`probe.melt_energy`), écrit le 2026-11-24.

Motif : le terme de fonte appris, parti d'une échelle de 1e-8 m/j, n'a pas bougé en quatre époques (gradients sous l'epsilon d'Adam). Avant de le reparamétrer, la sonde dit dans quelles conditions de mois, de température et de rayonnement la perte demande plus ou moins de fonte.
"""
import numpy as np
import torch

from meandre.hydrotel.snow import DegreJourModifie, init_state
from meandre.utils import settings
from meandre.vertical.learned_melt import PROBE_RN_EDGES, PROBE_T_EDGES, MeltEnergyProbe
from tests.test_learned_melt import N, snow_params


def test_default_is_off():
    assert settings.get("probe.melt_energy") == ""


def test_probe_is_neutral_and_its_gradient_says_where_melt_raises_the_loss(tmp_path):
    out = tmp_path / "sonde.npz"
    probe = MeltEnergyProbe(str(out)).double()
    snow = DegreJourModifie()
    p = snow_params()
    state = init_state(N)
    one = torch.ones(N, dtype=torch.float64)
    _, state = snow(-10.0 * one, -5.0 * one, 0.0 * one, 200.0 * one, torch.tensor(60.0, dtype=torch.float64), state, p)
    clone, probed = 0.0, 0.0
    s_clone, s_probe = dict(state), dict(state)
    for d in range(10):
        doy = torch.tensor(80.0 + d, dtype=torch.float64)
        a, s_clone = snow(-2.0 * one, 6.0 * one, 0.0 * one, 0.0 * one, doy, s_clone, p)
        e = probe(-2.0 * one, 6.0 * one, 12.0 * one, doy, s_probe.get("couvert_nival_mm", torch.zeros(N, dtype=torch.float64)))
        b, s_probe = snow(-2.0 * one, 6.0 * one, 0.0 * one, 0.0 * one, doy, s_probe, p, extra_melt_m=e)
        clone = clone + a.sum()
        probed = probed + b.sum()
    assert float(probed) == float(clone)
    # Une perte qui pénalise l'eau libérée : plus de fonte l'augmente, le gradient de la classe visitée est positif.
    probed.backward()
    g = np.load(out)
    i_t = int(np.searchsorted(PROBE_T_EDGES, 2.0, side="left"))
    i_rn = int(np.searchsorted(PROBE_RN_EDGES, 12.0, side="left"))
    assert g["grad"][2, i_t, i_rn] > 0
    assert np.count_nonzero(g["grad"]) == 1
    assert g["count"][2, i_t, i_rn] == 10 * N
    # Part du bloc : rangée sous le premier jour du bloc, égale au gradient total pour un seul bloc.
    probe.record_block(5)
    g = np.load(out)
    assert list(g["block_start"]) == [5]
    assert np.array_equal(g["block_grad"][0], g["grad"])


def test_node_day_variant_points_to_the_day_and_the_reach(tmp_path):
    """Variante par jour et par tronçon : la case la plus forte est le jour et le tronçon où l'énergie ajoutée touche la perte."""
    out = tmp_path / "sonde.npz"
    probe = MeltEnergyProbe(str(out), per_node_day=True).double()
    one = torch.ones(N, dtype=torch.float64)
    total = 0.0
    for d in range(3):
        e = probe(-2.0 * one, 6.0 * one, 12.0 * one, torch.tensor(80.0 + d, dtype=torch.float64), one)
        weight = torch.zeros(N, dtype=torch.float64)
        weight[1] = 1.0 if d == 2 else 0.0
        total = total + (e * weight).sum()
    total.backward()
    probe.record_block(0)
    g = np.load(out)
    assert int(g["top_day"][0]) == 82 and int(g["top_node"][0]) == 1
    assert g["top_grad"][0] > 0 and float(g["node_total"].sum()) == float(g["top_grad"][0])
