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
