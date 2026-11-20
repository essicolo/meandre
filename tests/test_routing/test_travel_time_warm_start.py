"""Reprise d'un point de reprise entraîné sous Muskingum avec le routage par temps de parcours.

Sous Muskingum, la sortie brute `K_musk_hours` du champ se lit entre deux bornes en heures. Sous `travel_time`,
la même sortie module le temps de parcours longueur / célérité d'un facteur exp(±1,5). Reprise telle quelle, une
sortie apprise pour le premier sens donnerait une célérité de 0,2 à 2,2 fois la célérité déclarée selon le
tronçon, sans qu'aucune donnée l'ait demandé. À la reprise, la ligne est donc remise à zéro : chaque tronçon
repart de la célérité déclarée.
"""
import dataclasses

import torch

from meandre.model import reset_routing_modulation
from meandre.spatial.field_network import SpatialParams
from meandre.utils import settings

ROW = [f.name for f in dataclasses.fields(SpatialParams)].index("K_musk_hours")


def _state():
    n = SpatialParams.N_PARAMS
    return {"spatial_encoder.fc_out.weight": torch.ones(n, 8), "spatial_encoder.fc_out.bias": torch.full((n,), -0.5)}


def test_muskingum_checkpoint_under_travel_time_restarts_from_declared_celerity():
    settings.override("routing.scheme", "travel_time", force=True)
    try:
        sd = _state()
        assert reset_routing_modulation(sd, {"settings": {}})
        assert float(sd["spatial_encoder.fc_out.weight"][ROW].abs().sum()) == 0.0
        assert float(sd["spatial_encoder.fc_out.bias"][ROW]) == 0.0
        # Les autres sorties ne sont pas touchées.
        assert float(sd["spatial_encoder.fc_out.bias"][ROW - 1]) == -0.5
        assert float(sd["spatial_encoder.fc_out.weight"][ROW + 1].sum()) == 8.0
    finally:
        settings.override("routing.scheme", "muskingum", force=True)


def test_travel_time_checkpoint_keeps_its_learned_modulation():
    settings.override("routing.scheme", "travel_time", force=True)
    try:
        sd = _state()
        assert not reset_routing_modulation(sd, {"settings": {"routing.scheme": "travel_time"}})
        assert float(sd["spatial_encoder.fc_out.bias"][ROW]) == -0.5
    finally:
        settings.override("routing.scheme", "muskingum", force=True)


def test_muskingum_run_keeps_the_checkpoint_untouched():
    sd = _state()
    assert not reset_routing_modulation(sd, {"settings": {}})
    assert float(sd["spatial_encoder.fc_out.bias"][ROW]) == -0.5
