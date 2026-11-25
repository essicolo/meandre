"""Banc de l'apprentissage restreint par nom (`trainer.learn_only_parameters`), écrit le 2026-11-24.

Motif : un affinage de tout le modèle déplace aussi ce qui était juste (R658 : quatre époques à 1e-4 dégradent la perte sur les jours mesurés, quelle que soit la pièce ajoutée). Pour juger une pièce apprise, on n'apprend qu'elle.
"""
import pytest
import torch

from meandre.training.trainer import restrict_trainable


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(3, 3)
        self.snow_learn_melt = torch.nn.Linear(3, 1)


def test_only_matching_parameters_stay_free():
    m = Toy()
    free = restrict_trainable(m, ["snow_learn_"])
    assert free == ["snow_learn_melt.weight", "snow_learn_melt.bias"]
    assert not m.body.weight.requires_grad and m.snow_learn_melt.weight.requires_grad


def test_frozen_parameters_do_not_move_under_adamw():
    m = Toy()
    restrict_trainable(m, ["snow_learn_"])
    before = m.body.weight.detach().clone()
    opt = torch.optim.AdamW(m.parameters(), lr=0.1, weight_decay=0.1)
    loss = (m.snow_learn_melt(m.body(torch.ones(2, 3))) ** 2).sum()
    loss.backward()
    opt.step()
    assert torch.equal(m.body.weight, before)


def test_a_pattern_that_matches_nothing_stops():
    with pytest.raises(ValueError):
        restrict_trainable(Toy(), ["inexistant_"])
