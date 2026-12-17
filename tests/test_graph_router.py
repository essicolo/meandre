"""Banc du routage du modèle de graphe (`experiments/graph-gru/train_graph.py`, Router) : une impulsion sur une chaîne de tronçons de longueurs du territoire. Par temps de parcours, elle arrive à l'exutoire, en centre de masse, à la somme des longueurs divisée par la célérité ; le Muskingum à sous-pas ne la retarde pas. Masse conservée dans les deux cas."""
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1] / "experiments" / "graph-gru"
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("train_graph", HERE / "train_graph.py")
tg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tg)

N = 40
LENGTH_M = np.full(N, 2500.0)  # tronçons de 2,5 km, ordre de grandeur des tronçons du réseau, 100 km de chaîne
DAYS = 30


def route_impulse(scheme, celerity):
    buf = io.BytesIO()
    np.savez(buf, topo_order=np.arange(N), edge_index=np.stack([np.arange(N - 1), np.arange(1, N)]), is_lake=np.zeros(N, bool), reach_length_m=LENGTH_M)
    buf.seek(0)
    g = np.load(buf)  # même interface que graph.npz
    cfg = {"routing": {"scheme": scheme, "celerity_m_s": celerity, "muskingum_x": 0.2, "substeps": 24, "operator_block": 4096, "lake_k_default": 1e-4, "lake_beta_default": 1.5, "compile_step": False}}
    router = tg.Router(cfg, g, np.arange(N), "cpu")
    q_prev = torch.zeros(N)
    lake_s = torch.zeros(0)
    out = []
    for day in range(DAYS):
        q_lat = torch.zeros(N)
        if day == 0:
            q_lat[0] = 1.0
        q_prev, lake_s = router.step(q_lat, q_prev, torch.zeros(N), lake_s)
        out.append(float(q_prev[-1]))
    return np.array(out)


@pytest.mark.parametrize("celerity", [0.5, 0.7, 1.0])
def test_travel_time_delays_by_length_over_celerity(celerity):
    q = route_impulse("travel_time", celerity)
    assert abs(q.sum() - 1.0) < 1e-3
    expected = LENGTH_M.sum() / celerity / tg.SECONDS_PER_DAY
    assert abs((q * np.arange(DAYS)).sum() / q.sum() - expected) < 0.05 * expected + 0.05


def test_muskingum_substeps_do_not_translate():
    q = route_impulse("muskingum", 1.0)
    assert abs(q.sum() - 1.0) < 1e-3
    assert (q * np.arange(DAYS)).sum() / q.sum() < 0.2  # moins de 5 h de retard sur 100 km, là où l'onde à 1 m/s en met 28


def test_open_water_store_closes_balance_and_delays_rain():
    torch.manual_seed(0)
    days, n = 3650, 5
    precip = torch.clamp(torch.randn(days, n) * 8.0 - 3.0, min=0.0).double()
    etp = (2.0 + 1.5 * torch.cos(torch.arange(days).double() / 365.0 * 6.283)[:, None]).expand(days, n).clone()
    is_lake = torch.tensor([False, False, False, False, True])
    keep = torch.exp(torch.tensor(-1.0 / 10.0, dtype=torch.float64))
    water = torch.zeros(n, dtype=torch.float64)
    flows = []
    for d in range(days):
        water, flow = tg.open_water_day(water, precip[d], etp[d], keep, is_lake)
        flows.append(flow)
    flows = torch.stack(flows)
    # bilan : pluie = apport net au tronçon + évaporation totale (ETP entière, le déficit étant pris au tronçon) + stock final
    residual = precip.sum(0) - flows.sum(0) - etp.sum(0) - water
    assert float(residual.abs().max()) < 1e-8 * float(precip.sum())
    assert bool((water >= 0.0).all())
    # une averse sur un étang vide : rendue en dix jours de temps de séjour, pas le jour même ; le lac routé la rend le jour même
    w0 = torch.zeros(n, dtype=torch.float64)
    _, first = tg.open_water_day(w0, torch.full((n,), 20.0, dtype=torch.float64), torch.zeros(n, dtype=torch.float64), keep, is_lake)
    assert float(first[0]) < 0.1 * 20.0
    assert abs(float(first[4]) - 20.0) < 1e-12


def test_band_penalty_is_zero_inside_and_grows_outside():
    """Contrainte de plage sur les temps de vidange : nulle quand le rapport simulé sur observé reste dans [1/1,5 ; 1,5], égale au logarithme de l'excès au-delà."""
    t = torch.arange(200, dtype=torch.float64)
    q_obs = 10.0 * torch.exp(-t / 20.0)
    low = torch.ones(200, 1, dtype=torch.bool)
    high = torch.ones(200, 1, dtype=torch.bool)
    _, _, tau = tg.recession_masks(q_obs[:, None].numpy(), np.zeros((200, 1)), np.full(200, 7), {"months": [7], "dry_precip_mm": 1.0, "min_days": 10, "low_quantile": 1.0, "high_quantile": 0.0})
    tau = torch.tensor(tau)
    fit = torch.ones(1, dtype=torch.bool)
    band = float(np.log(1.5))
    for factor, expected in ((1.2, 0.0), (3.0, 2.0 * (np.log(3.0) - band))):
        q_sim = 10.0 * torch.exp(-t / (20.0 * factor))
        _, ratios, outside = tg.recession_term(q_sim[:, None], low, high, tau, fit, band=band)
        assert ratios[0] == pytest.approx(factor, rel=0.05)
        assert float(outside) == pytest.approx(expected, abs=0.05)
