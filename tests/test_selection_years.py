"""Banc des années de sélection (`trainer.selection_years`), écrit le 2026-11-25.

Une année de sélection est rejouée sans gradient depuis l'état photographié au début du bloc d'entraînement qui contient son premier janvier. À poids inchangés, le débit rejoué doit être celui de la simulation continue au bit près, et le rejeu ne doit rien changer à la suite de l'entraînement.
"""
from types import SimpleNamespace

import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.field_outputs import synthetic_case
from meandre.training.selection_years import capture, masked_observations, replay, selection_windows
from meandre.utils import settings

BLOCK = 40


def _data(case):
    mask = torch.tensor([False, False, True, False, False, True])
    return SimpleNamespace(forcing=case["forcing"], graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], station_mask=mask)


def _block(model, case, state, a, b, first):
    with torch.no_grad():
        return model.simulate(forcing=case["forcing"][a:b], initial_state=state, graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"].slice(a, b), day_of_year=case["day_of_year"][a:b], continue_state=not first)


def test_defaults_are_off():
    assert settings.get("trainer.selection_years") == ""
    assert settings.get("trainer.selection_years_in_gradient") is False


def test_windows_are_calendar_years_in_forcing_days():
    w = selection_windows("2008, 2011", "2000-01-01", slice(366, 9000))
    assert w == [(2008, 2922, 3288), (2011, 4018, 4383)]
    with pytest.raises(ValueError):
        selection_windows("2000", "2000-01-01", slice(366, 9000))


def test_masked_observations_leave_the_original_intact():
    q = torch.arange(20.0).reshape(10, 2)
    m = masked_observations(q, [(0, 5, 8)], train_start=2)
    assert torch.isnan(m[3:6]).all() and not torch.isnan(m[:3]).any() and not torch.isnan(m[6:]).any()
    assert not torch.isnan(q).any()


def test_replay_gives_the_continuous_flow_and_leaves_the_model_as_it_was():
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    case = synthetic_case()
    data = _data(case)
    with torch.no_grad():
        continuous = model.simulate(**case)[0]
    start, stop = 90, 130
    state, photo, flows = case["initial_state"], None, []
    for k, a in enumerate(range(0, 150, BLOCK)):
        b = min(a + BLOCK, 150)
        if a <= start < b:
            photo = capture(model, state, a, continue_state=k > 0)
        if a == 120:
            selected = replay(model, photo, data, start, stop)
        q, state = _block(model, case, state, a, b, first=k == 0)
        flows.append(q)
    assert continuous[start:stop].max() > 0.1, "le banc ne produit pas de débit dans la fenêtre"
    assert torch.equal(selected, continuous[start:stop][:, data.station_mask])
    assert torch.equal(torch.cat(flows), continuous), "le rejeu a déplacé l'état interne du modèle"


@pytest.mark.parametrize("in_gradient", [True, False])
def test_trainer_scores_the_selection_year_with_the_weights_of_the_epoch(monkeypatch, in_gradient):
    """Une époque à taux nul : la perte de l'année 2001 rejouée à la validation est celle de la simulation continue ; hors gradient, ses débits observés sont retirés de l'entraînement seulement."""
    from meandre.training.loss import HydroLoss
    from meandre.training.trainer import Trainer, TrainingConfig, TrainingData
    monkeypatch.setenv("MEANDRE_ANNEES_SELECTION", "2001")
    monkeypatch.setenv("MEANDRE_ANNEES_SELECTION_GRADIENT", "1" if in_gradient else "0")
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    case = synthetic_case(n_days=800)
    mask = torch.tensor([False, False, True, False, False, True])
    with torch.no_grad():
        continuous = model.simulate(**case)[0]
    q_obs = 1.2 * continuous[:, mask] + 0.05
    data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=mask, station_idx=torch.tensor([2, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(0, 731), val_slice=slice(731, 800))
    val = TrainingData(**{**data.__dict__, "q_obs": q_obs[731:]})
    cfg = TrainingConfig(lr=0.0, n_epochs=1, chunk_steps=90, spinup_steps=0, warmup_epochs=0)
    trainer = Trainer(model, HydroLoss(w_kge=1.0, w_pbias=0.5, per_station=True), train_data=data, val_data=val, config=cfg)
    trainer._prepare_selection_years()
    trainer._train_epoch()
    out = trainer._val_epoch()
    expected = trainer._validation_discharge_loss(q_obs[366:731], continuous[366:731][:, mask], case["day_of_year"][366:731])
    assert out["loss_2001"] == pytest.approx(expected, rel=1e-6)
    assert out["loss"] != out["loss_validation"]
    assert bool(torch.isnan(trainer.train_data.q_obs[366:731]).all()) is (not in_gradient)
    assert not torch.isnan(trainer._selection_obs).any()
