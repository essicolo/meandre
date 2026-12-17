"""Banc de la sonde du gradient par blocs contre la série entière (`probe.block_vs_series_gradient`, 2026-11-30).

Trois propriétés, sur le petit domaine fabriqué des tests d'intégration, sur le processeur :
1. un seul bloc couvrant la période : la somme des blocs (A) et la série entière (B) donnent la même dérivée, terme par terme ;
2. sonde éteinte : un entraînement est identique au bit à celui du code d'avant la sonde, et la sonde ne laisse aucune trace sur un entraînement qui la suit ;
3. la dérivée (B) par rapport au logarithme d'un multiplicateur concorde avec une différence finie centrée de la perte de la série.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from meandre.model import HydroModel
from meandre.probes.block_vs_series import _run_epoch, run_probe
from meandre.probes.field_outputs import synthetic_case
from meandre.training.loss import HydroLoss
from meandre.training.trainer import Trainer, TrainingConfig, TrainingData

MASK = torch.tensor([False, False, True, False, False, True])
BASE_COMMIT = "b49368c"


def _trainer(n_days, chunk, lr=0.0, trainer_class=Trainer, **config):
    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False)
    case = synthetic_case(n_days=n_days)
    with torch.no_grad():
        continuous = model.simulate(**case)[0]
    # Observé : simulé déformé, pour que tous les termes aient un gradient.
    q_obs = 1.3 * continuous[:, MASK] * (1.0 + 0.2 * torch.sin(torch.arange(n_days, dtype=torch.float32) / 7.0))[:, None] + 0.05
    data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=MASK, station_idx=torch.tensor([2, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(0, n_days), val_slice=slice(0, n_days))
    cfg = TrainingConfig(lr=lr, n_epochs=1, chunk_steps=chunk, spinup_steps=0, warmup_epochs=0, random_chunk_offset=False, w_prior=0.005, **config)
    loss = HydroLoss(w_kge=1.0, w_pbias=0.5, w_mse=0.1, w_log_mse=0.3, w_low_flow=1.0, w_fdc_low=1.0, w_dq=0.5, per_station=True)
    return trainer_class(model, loss, train_data=data, val_data=data, config=cfg)


def test_one_block_gives_the_series_gradient(tmp_path, monkeypatch):
    """Bloc de 60 jours plus un reste de 20 jours fusionné : un seul bloc ; (A) = (B) terme par terme."""
    monkeypatch.setenv("MEANDRE_PAS_PAR_BLOC", "1")
    trainer = _trainer(80, chunk=60, chunk_merge_days=30)
    out = run_probe(trainer, str(tmp_path / "sonde.npz"))
    assert len(out["block_start"]) == 1
    assert {"kge", "pbias", "mse", "log_mse", "etiage", "fdc_bas", "dq", "prior"} <= set(out["terms"])
    assert float(np.abs(out["B_total"]).max()) > 1e-4, "le banc ne produit pas de gradient"
    np.testing.assert_allclose(out["A_sum"], out["B_sum"], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(out["A_node"], out["B_node"], rtol=1e-5, atol=1e-9)
    assert float(out["A_loss"]) == pytest.approx(float(out["B_loss"]), rel=1e-7)
    # La somme des termes pondérés reconstitue la perte du bloc.
    assert float(out["A_max_residual"]) < 1e-5
    # Une seule passe par le total donne la même dérivée que la somme des termes.
    monkeypatch.setenv("MEANDRE_SONDE_BLOC_SERIE_TERMES", "0")
    total = run_probe(trainer, str(tmp_path / "total.npz"))
    assert list(total["terms"]) == ["total"]
    np.testing.assert_allclose(total["A_total"], out["A_total"], rtol=1e-3, atol=1e-4 * float(np.abs(out["A_total"]).max()))


def test_several_blocks_with_segments(tmp_path, monkeypatch):
    """Plusieurs blocs et recalcul par segments : la sonde passe (pas de « backward through the graph a second time »), (A) est la somme de ses blocs, et (A) diffère de (B)."""
    monkeypatch.setenv("MEANDRE_PAS_PAR_BLOC", "1")
    monkeypatch.setenv("MEANDRE_SEGMENT_GRADIENT", "10")
    trainer = _trainer(100, chunk=30, chunk_merge_days=10, burn_in_days=5, burn_in_first_days=10)
    out = run_probe(trainer, str(tmp_path / "sonde.npz"))
    assert len(out["block_start"]) >= 3
    kept = out["block_kept"]
    np.testing.assert_allclose(out["block_total"][kept].sum(axis=0), out["A_total"], rtol=1e-6, atol=1e-10)
    assert not np.allclose(out["A_total"], out["B_total"], rtol=1e-3)


def _load_base_trainer(directory):
    """Trainer du commit de base, chargé à part, pour comparer l'entraînement au bit près."""
    root = Path(__file__).resolve().parents[1]
    try:
        source = subprocess.run(["git", "show", f"{BASE_COMMIT}:meandre/training/trainer.py"], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {BASE_COMMIT} introuvable")
    path = directory / "trainer_base_block_vs_series.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("trainer_base_block_vs_series", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Trainer


def _parameters_after_epoch(trainer):
    trainer._train_epoch()
    return {n: p.detach().clone() for n, p in trainer.model.named_parameters()}


@pytest.mark.parametrize("step_per_block", ["1", "0"])
def test_probe_off_leaves_training_bit_identical(tmp_path, monkeypatch, step_per_block):
    monkeypatch.setenv("MEANDRE_PAS_PAR_BLOC", step_per_block)
    reference = _parameters_after_epoch(_trainer(90, chunk=30, lr=1e-2, trainer_class=_load_base_trainer(tmp_path)))
    current = _parameters_after_epoch(_trainer(90, chunk=30, lr=1e-2))
    assert any(not torch.equal(reference[n], p) for n, p in _trainer(90, chunk=30).model.named_parameters()), "l'entraînement n'a rien déplacé"
    for name, value in reference.items():
        assert torch.equal(value, current[name]), name
    # La sonde passée avant l'entraînement ne laisse aucune trace : multiplicateurs, gradients, état.
    probed = _trainer(90, chunk=30, lr=1e-2)
    run_probe(probed, str(tmp_path / "sonde.npz"))
    assert not getattr(probed.model.spatial_encoder, "multipliers", None)
    assert all(p.grad is None or not p.grad.any() for p in probed.model.parameters())
    after = _parameters_after_epoch(probed)
    for name, value in reference.items():
        assert torch.equal(value, after[name]), name


def _series_loss(trainer, field, factor):
    """Perte (B) de la série entière avec un multiplicateur uniforme posé sur une sortie, sans gradient sur les multiplicateurs."""
    losses = []

    class _Loss:
        def __call__(self, *, loss_chunk, weight, **_):
            losses.append(float(loss_chunk.detach()) * float(weight))

    trainer.model.spatial_encoder.multipliers = {field: torch.tensor(factor, dtype=torch.float64).float()}
    try:
        _run_epoch(trainer, _Loss(), single_block=True)
    finally:
        trainer.model.spatial_encoder.multipliers = None
    return sum(losses)


def test_derivative_matches_central_difference(tmp_path, monkeypatch):
    monkeypatch.setenv("MEANDRE_PAS_PAR_BLOC", "1")
    monkeypatch.setenv("MEANDRE_SONDE_BLOC_SERIE_TERMES", "0")
    trainer = _trainer(90, chunk=30)
    out = run_probe(trainer, str(tmp_path / "sonde.npz"))
    fields = list(out["fields"])
    # Sorties du routage : la perte y est lisse. Les sorties du sol ne se prêtent pas à une différence finie sur ce banc : la perte de la série y a des cassures à l'échelle de 1e-3 du multiplicateur (K_c : 2,5312, 2,5294, 2,5330, 2,5377 pour ln m = −6, −4, −2, 0 millièmes), et Z2, Z3 dimensionnent en plus le maillage du gel par leur moyenne détachée, effet que la différence finie voit et le gradient non.
    smooth_fields = ["K_musk_hours", "x_musk"]
    h = 1e-3
    for field in smooth_fields:
        analytic = float(out["B_total"][fields.index(field)])
        assert abs(analytic) > 1e-2, f"dérivée trop faible pour une différence finie sur {field}"
        # Multiplicateur m = exp(±h) : dérivée par rapport au logarithme ; pas de 1e-3 sur ln m.
        plus = _series_loss(trainer, field, float(np.exp(h)))
        minus = _series_loss(trainer, field, float(np.exp(-h)))
        numeric = (plus - minus) / (2.0 * h)
        assert numeric == pytest.approx(analytic, rel=2e-3), f"{field} : analytique {analytic:.6e}, différence finie {numeric:.6e}"
