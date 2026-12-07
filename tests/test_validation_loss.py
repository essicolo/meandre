"""Perte de debit sur la validation, pour choisir le point de reprise sur l'etiage (2026-10-01).

`best_metric = "val_loss"` lisait une cle « loss » que la validation ne remplissait pas.
La perte de validation doit reprendre les poids de la perte d'entrainement, terme d'etiage
compris, et preferer un hydrogramme dont l'etiage est juste.
"""
import types

import torch

from meandre.training.trainer import Trainer


def _fake_trainer(**poids):
    tr = Trainer.__new__(Trainer)
    default = dict(w_kge=1.0, w_pbias=0.5, w_log_mse=0.0, w_low_flow=0.0, w_fdc_low=0.0)
    default.update(poids)
    tr.loss_fn = types.SimpleNamespace(**default)
    return tr


def _series():
    t = torch.arange(730, dtype=torch.float32)
    q = 2.0 + 1.5 * torch.sin(2 * torch.pi * t / 365.0) + 0.3 * torch.sin(2 * torch.pi * t / 17.0)
    return q.unsqueeze(1)


def test_low_flow_too_high_costs_with_low_flow_term():
    q = _series()
    high = torch.where(q < 1.5, q * 1.4, q)
    without = _fake_trainer()
    avec = _fake_trainer(w_low_flow=1.0)
    assert avec._validation_discharge_loss(q, high) > without._validation_discharge_loss(q, high)
    assert avec._validation_discharge_loss(q, q) < 1e-3


def test_too_short_station_ignored():
    q = _series()
    q_short = q.clone()
    q_short[20:] = float("nan")
    assert _fake_trainer()._validation_discharge_loss(q_short, q) == float("inf")


def test_every_discharge_term_of_the_training_loss_counts():
    """Perte reconditionnee (2026-12-07) : chaque terme de debit pose dans [loss] compte dans la perte de validation, qui choisit l'epoque ; un terme absent y serait invisible."""
    from meandre.training import loss as L
    q = _series()
    sim = 0.9 * q.roll(3, 0) + 0.1
    thr = torch.quantile(q[:, 0], 0.75).reshape(1)
    expected = {"w_r": L.differentiable_r_loss, "w_beta": L.differentiable_beta_loss, "w_gamma": L.differentiable_gamma_loss, "w_dq": L.differentiable_dq_loss, "w_peak_ratio": lambda o, s: L.differentiable_peak_ratio_loss(o, s, thr[0])}
    for name, f in expected.items():
        tr = _fake_trainer(w_kge=0.0, w_pbias=0.0, **{name: 1.0})
        tr.loss_fn.peak_threshold = thr
        got = tr._validation_discharge_loss(q, sim)
        want = float(f(q[:, 0], sim[:, 0]))
        assert want > 1e-3 and abs(got - want) < 1e-5, (name, got, want)
