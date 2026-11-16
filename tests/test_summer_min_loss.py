"""Terme des minimums d'été : écart des logarithmes du plus bas débit moyen sur 7 jours de chaque été."""
import math

import pandas as pd
import torch

from meandre.training.loss import HydroLoss, differentiable_summer_min_loss, summer_minimum_errors

DATES = pd.date_range("2001-01-01", "2003-12-31")
DOY = torch.tensor(DATES.dayofyear.to_numpy())


def _series(n_stations=2, seed=0):
    torch.manual_seed(seed)
    season = 5.0 + 4.0 * torch.cos(2 * math.pi * DOY / 365.0)
    return (season.unsqueeze(1) * (1.0 + 0.3 * torch.rand(len(DATES), n_stations))).double()


def test_zero_if_identical_else_log_ratio():
    qo = _series()
    assert float(differentiable_summer_min_loss(qo, qo.clone(), DOY).abs().max()) == 0.0
    loss = differentiable_summer_min_loss(qo, qo * 1.5, DOY)
    assert torch.allclose(loss, torch.full_like(loss, math.log(1.5)), atol=1e-3)


def test_gradient_only_on_the_minimum_window_of_each_summer():
    qo = _series(1)
    qs = (qo * 1.2).requires_grad_(True)
    differentiable_summer_min_loss(qo, qs, DOY).sum().backward()
    touched = (qs.grad[:, 0] != 0).nonzero().flatten()
    assert len(touched) == 3 * 7
    assert all(DATES[int(i)].month in (6, 7, 8, 9) for i in touched)


def test_summer_with_too_many_gaps_is_ignored():
    qo = _series(1)
    qo[(DATES.year == 2002) & (DATES.month == 7)] = float("nan")
    _, eligible, _ = summer_minimum_errors(qo, qo * 1.2, DOY)
    assert eligible[:, 0].tolist() == [True, False, True]


def test_history_gives_value_of_whole_series_and_gradient_through_block():
    qo = _series()
    qs_full = qo * 1.3
    split = int((DATES < "2003-01-01").sum())
    block = qs_full[split:].clone().requires_grad_(True)
    loss_fn = HydroLoss(w_kge=0.0, w_pbias=0.0, w_nse=0.0, w_summer_min=1.0, w_physics=0.0, per_station=True)
    days = torch.arange(len(DATES))
    loss_fn.day_block, loss_fn.doy_block = days[split:], DOY[split:]
    loss_fn.day_hist, loss_fn.doy_hist = days[:split], DOY[:split]
    loss, comps = loss_fn(q_obs=qo[split:], q_sim=block, station_mask=torch.ones(2, dtype=torch.bool), q_obs_hist=qo[:split], q_sim_hist=qs_full[:split])
    expected = float(differentiable_summer_min_loss(qo, qs_full, DOY).mean())
    assert abs(float(comps["summer_min_loss"]) - expected) < 1e-6
    loss.backward()
    assert bool((block.grad != 0).any())


def test_weight_is_set_on_the_loss():
    assert HydroLoss(w_summer_min=0.4).w_summer_min == 0.4
