"""Banc de la sensibilité propagée sous le sol à tranches (`column.deep_slices`, état « slices » de `trainer.propagated_state_gradient_states`), écrit le 2026-12-01 (registre R695).

Sous le sol à tranches, l'eau des couches 2 et 3 vit dans les teneurs des tranches, état interne de la colonne (`HydrotelColumn._aux.slices`), et non dans HydroState : theta2 et theta3 n'en sont que des moyennes. Sans l'état « slices », la sensibilité propagée n'en porte qu'une projection de rang deux.

Cas fabriqué du banc du gradient de l'équilibre (six tronçons, départ à l'équilibre, trois blocs à poids figés), cinq tranches, schéma de Newton. La sonde compare le gradient par blocs corrigé (A') au gradient de la série entière (B'), même départ. Avec l'état « slices », (A') doit rejoindre (B') ; l'état de fin de chaque bloc doit être celui que reçoit le bloc suivant. Crochet posé ou non, la simulation est identique au bit ; réglage éteint, l'entraînement est identique au bit à celui du commit de base.
"""
import time

import numpy as np
import pytest
import torch

from meandre.training import propagated_gradient as pg
from meandre.vertical import soil_processes
from tests.test_equilibrium_gradient import CYCLE, MASK, N_CYCLES, SETTINGS, _model_case, _with
from tests.test_propagated_gradient import _load_base_trainer

N_SLICES = 5
SLICES = {**SETTINGS, "column.n_substeps": 8, "column.equilibrium_start_max_cycles": 3, "column.deep_slices": N_SLICES, "column.slices_saturation_scheme": "newton", "column.interlayer_conductivity": "harmonic", "column.retention": "van_genuchten"}


def _slices_model_case():
    model, case = _model_case()
    assert model.vertical_column.deep_slices == N_SLICES
    # Sol a tranches : ecoulement lateral de Dupuit par tranche, longueur de versant du territoire (banc du sol a tranches).
    model.vertical_column.soil_profile = soil_processes.from_toml({"layers": 3, "process": [{"layer": 3, "kind": "lateral", "form": "BASE_DUPUIT", "factor": 6.0}]})
    case["territorial"].physical["hillslope_length_m"] = torch.full((6,), 241.0)
    return model, case


def _run_probe(tmp_path, monkeypatch, states, name):
    from meandre.probes.block_vs_series import run_probe
    from meandre.training.loss import HydroLoss
    from meandre.training.trainer import Trainer, TrainingConfig, TrainingData

    _with(monkeypatch, **SLICES, **{"trainer.propagated_state_gradient": True, "trainer.propagated_state_gradient_states": states, "trainer.step_per_block": True, "probe.block_vs_series_by_term": False})
    model, case = _slices_model_case()
    with torch.no_grad():
        model.spatial_encoder.multipliers = {"theta_wp_3": torch.tensor(1.16), "Z2": torch.tensor(0.86)}
        q_obs = model.simulate(**case)[0][CYCLE:, MASK].clone()
        model.spatial_encoder.multipliers = None
    model, case = _slices_model_case()
    end = N_CYCLES * CYCLE
    data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=MASK, station_idx=torch.tensor([1, 3, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(CYCLE, end), val_slice=slice(end - CYCLE, end))
    cfg = TrainingConfig(lr=0.0, n_epochs=1, chunk_steps=CYCLE, spinup_steps=CYCLE, warm_spinup_steps=0, warmup_epochs=0, burn_in_days=0, burn_in_first_days=0, chunk_anchor_doy=1, chunk_anchor_jitter_days=1, grad_clip=1e12)

    class SquaredError(HydroLoss):
        def forward(self, q_obs, q_sim, station_mask, **kwargs):
            return ((q_sim[:, station_mask] - q_obs) ** 2).mean(), {}

    seen = []
    original = pg.PropagatedSensitivity.__init__

    def init(self, *a, **k):
        original(self, *a, **k)
        seen.append(self)

    monkeypatch.setattr(pg.PropagatedSensitivity, "__init__", init)
    t0 = time.perf_counter()
    out = run_probe(Trainer(model, SquaredError(), train_data=data, val_data=data, config=cfg), str(tmp_path / f"{name}.npz"))
    return out, seen, time.perf_counter() - t0


def _cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def test_slices_state_closes_the_gap_to_the_series(tmp_path, monkeypatch):
    """Avec l'état « slices », (A') rejoint (B') : cosinus > 0,9999, écart relatif < 5 % et aucun signe faux sur les sorties significatives, le rapport (A')/(B') étant le même pour toutes les sorties ; sans lui, une part de l'écart dépend de la sortie. Continuité exacte de l'état d'un bloc au suivant, tranches comprises."""
    base, _, t_base = _run_probe(tmp_path, monkeypatch, "theta1,theta2,theta3,S_gw", "sans")
    full, seen, t_full = _run_probe(tmp_path, monkeypatch, "theta1,theta2,theta3,S_gw,slices", "avec")
    bp, ap, a = full["B_prime_total"], full["A_prime_total"], full["A_total"]
    significant = np.abs(bp) > 1e-2 * np.abs(bp).max()
    rel = float(np.max(np.abs(ap - bp)[significant] / np.abs(bp)[significant]))
    rel_base = float(np.max(np.abs(base["A_prime_total"] - base["B_prime_total"])[significant] / np.abs(base["B_prime_total"])[significant]))
    print(f"cosinus (A)/(B') {_cos(a, bp):.4f} ; sans l'etat des tranches (A')/(B') {_cos(base['A_prime_total'], base['B_prime_total']):.6f}, ecart relatif max {rel_base:.3g}, signes faux {int((base['A_prime_total'] * base['B_prime_total'] < 0)[significant].sum())} ; avec (A')/(B') {_cos(ap, bp):.6f}, ecart relatif max {rel:.3g}, signes faux {int((ap * bp < 0)[significant].sum())} ; sonde {t_base:.0f} s contre {t_full:.0f} s")
    prop = [s for s in seen if s.with_slices]
    assert prop and prop[0].fields[-N_SLICES:] == [f"slices[{k}]" for k in range(N_SLICES)]
    blocks = [s for s in prop if s.stats["blocks"] > 1]
    assert blocks, "aucune sensibilite propagee sur plusieurs blocs"
    for s in blocks:
        assert s.stats["continuity"] == 0.0
        assert s.stats["non_finite_nodes"] == 0
    assert _cos(ap, bp) > 0.9999
    assert rel < 0.05
    assert int((ap * bp < 0)[significant].sum()) == 0
    # Ce qui reste de l'ecart (A')/(B') est un facteur commun a toutes les sorties (etats hors du sol, detaches) ; sans l'etat des tranches s'y ajoute une part propre a chaque sortie.
    ratio, ratio_base = ap[significant] / bp[significant], base["A_prime_total"][significant] / base["B_prime_total"][significant]
    print(f"rapport (A')/(B') sur les sorties significatives : etendue {np.ptp(ratio_base):.4f} sans l'etat des tranches, {np.ptp(ratio):.4f} avec")
    assert np.ptp(ratio) < 0.003
    assert np.ptp(ratio) < 0.5 * np.ptp(ratio_base)


def test_slices_hook_leaves_the_simulation_unchanged(monkeypatch):
    """Les tranches remplacées par des feuilles de même valeur : débit, tranches et état de fin identiques au bit."""
    from meandre.training.equilibrium_gradient import SliceLeaves

    _with(monkeypatch, **SLICES)
    model, case = _slices_model_case()
    with torch.no_grad():
        _, s0 = model.simulate(**case)[:2]
    snapshot = model._snapshot_attributes()
    block = dict(case, forcing=case["forcing"][:CYCLE], day_of_year=case["day_of_year"][:CYCLE], withdrawals=case["withdrawals"].slice(0, CYCLE))
    block.pop("initial_state", None)
    q_ref, s_ref = model.simulate(**block, initial_state=s0, continue_state=True)[:2]
    sl_ref = model.vertical_column._aux.slices.detach().clone()
    model._restore_attributes(snapshot)
    leaves = SliceLeaves(model.vertical_column)
    q, s = model.simulate(**block, initial_state=s0, continue_state=True)[:2]
    leaves.release()
    assert leaves.start_values is not None and model.vertical_column.slices_start_hook is None
    assert torch.equal(q.detach(), q_ref.detach())
    assert torch.equal(model.vertical_column._aux.slices.detach(), sl_ref)
    for f in ("theta1", "theta2", "theta3", "S_gw"):
        assert torch.equal(getattr(s, f).detach(), getattr(s_ref, f).detach()), f


def test_setting_off_training_is_bit_identical_under_slices(tmp_path, monkeypatch):
    """Sol à tranches, départ à l'équilibre, un pas par bloc, deux époques, réglage éteint : mêmes poids au bit près que l'entraîneur du commit de base."""
    from meandre.training.loss import HydroLoss
    from meandre.training.trainer import Trainer, TrainingConfig, TrainingData

    _with(monkeypatch, **SLICES, **{"trainer.step_per_block": True})

    class SquaredError(HydroLoss):
        def forward(self, q_obs, q_sim, station_mask, **kwargs):
            return ((q_sim[:, station_mask] - q_obs) ** 2).mean(), {}

    out = []
    for trainer_class in (_load_base_trainer(tmp_path), Trainer):
        model, case = _slices_model_case()
        with torch.no_grad():
            q_obs = 1.2 * model.simulate(**case)[0][CYCLE:, MASK].clone()
        torch.manual_seed(0)
        model, case = _slices_model_case()
        end = N_CYCLES * CYCLE
        data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=MASK, station_idx=torch.tensor([1, 3, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(CYCLE, end), val_slice=slice(end - CYCLE, end))
        cfg = TrainingConfig(lr=1e-2, n_epochs=2, chunk_steps=CYCLE, spinup_steps=CYCLE, warm_spinup_steps=0, warmup_epochs=0, burn_in_days=0, burn_in_first_days=0, chunk_anchor_doy=1, chunk_anchor_jitter_days=1, tbptt_steps=20)
        trainer = trainer_class(model, SquaredError(), train_data=data, val_data=data, config=cfg)
        for epoch in range(2):
            trainer._cur_epoch = epoch
            trainer._train_epoch()
        out.append({n: p.detach().clone() for n, p in model.named_parameters()})
    for name, value in out[0].items():
        assert torch.equal(value, out[1][name]), name


def test_equilibrium_gradient_states_refuse_slices(monkeypatch):
    from meandre.training.trainer import Trainer

    _with(monkeypatch, **{"trainer.equilibrium_gradient_states": "theta1,slices"})
    trainer = Trainer.__new__(Trainer)
    trainer.model = SimpleModel()
    trainer._eq_point = {"cycle": {"day_of_year": [1]}}
    with pytest.raises(ValueError, match="slices"):
        trainer._equilibrium_jacobians()


class SimpleModel:
    keep_equilibrium_point = False
