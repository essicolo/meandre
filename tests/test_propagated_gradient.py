"""Banc de la sensibilité de l'état propagée d'un bloc au suivant (`trainer.propagated_state_gradient`), écrit le 2026-12-01 (registre R694).

Premier banc : les trois réservoirs linéaires lents du banc du gradient de l'équilibre (constantes de temps de 2,5 à 12 ans), pluie annuelle variant de 10 %, douze blocs d'un an. La récurrence J_{k+1} = A_k J_k + B_k est exacte à paramètres figés : le gradient par blocs corrigé doit égaler le gradient exact de la série entière (différences finies), que l'état de départ soit l'équilibre recalculé (J_0 = (I − A)⁻¹ B) ou un état fixe (J_0 = 0). Le gradient corrigé par l'équilibre seul n'y parvient pas sous un climat variable.

Second banc : le petit domaine fabriqué (HydroModel, colonne d'Hydrotel, départ à l'équilibre, trois blocs) ; le gradient de l'entraîneur, réglage allumé, doit se rapprocher du gradient exact plus que le gradient tronqué ; sa comparaison fine à la correction par l'équilibre utilise la sonde (B'). Réglage éteint : entraînement identique au bit à celui du commit de base.
"""
import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from meandre.training.equilibrium_gradient import equilibrium_sensitivity
from meandre.training.propagated_gradient import PropagatedSensitivity
from meandre.utils import settings
from tests.test_equilibrium_gradient import K0, YEAR, _case, _cosine, _cycle_jacobians, _equilibrium, _finite_differences, _mse, _reference, _run, _trainer_gradient, _with, SETTINGS, _block_gradient

BASE_COMMIT = "aadab9f"


@dataclass
class _Reservoir:
    s: torch.Tensor


def test_defaults():
    assert settings.get("trainer.propagated_state_gradient") is False
    assert settings.get("trainer.propagated_state_gradient_states") == "theta1,theta2,theta3,S_gw"
    assert settings.get("trainer.propagated_state_gradient_start") == "equilibrium"


def test_equilibrium_sensitivity_is_the_inverse():
    torch.manual_seed(0)
    a = 0.3 * torch.rand(5, 3, 3, dtype=torch.float64)
    b = torch.randn(5, 3, 4, dtype=torch.float64)
    sens, _, converged = equilibrium_sensitivity(a, b, 500, 1e-14)
    assert converged
    torch.testing.assert_close(sens, torch.linalg.solve(torch.eye(3, dtype=torch.float64) - a, b))


def _propagated_gradient(k, cycle, train, q_obs, start, start_state=None):
    """Gradient par blocs d'un an corrigé par la sensibilité propagée, par la classe de l'entraîneur ; un modèle factice porte le crochet."""
    kk = k.clone().requires_grad_(True)
    s = _equilibrium(k, cycle).detach() if start_state is None else start_state
    J0 = None
    if start == "equilibrium":
        a, b = _cycle_jacobians(k, cycle)
        J0, _, converged = equilibrium_sensitivity(a, b, 2000, 1e-14)
        assert converged
    prop = PropagatedSensitivity(["s"], J0)
    model = SimpleNamespace(spatial_leaf_hook=None)
    grad = torch.zeros_like(k)
    for y in range(train.shape[0] // YEAR):
        state = prop.begin_block(model, _Reservoir(s))
        # Sortie du champ factice, posée à la place du crochet du modèle : un tenseur intermédiaire relié au paramètre, comme les sorties du champ le sont aux poids.
        prop.params = kk * 1.0
        q, s_next = _run(state.s, prop.params, train[y * YEAR:(y + 1) * YEAR])
        prop.end_forward(model, SimpleNamespace(s=s_next))
        kk.grad = None
        _mse(q, q_obs[y * YEAR:(y + 1) * YEAR], q_obs.numel()).backward()
        grad = grad + kk.grad + prop.correction(prop.state_gradient())
        prop.advance()
        s = s_next.detach()
    return grad[:, 0]


def _finite_differences_fixed_start(k, s0, train, q_obs):
    out = []
    for i in range(k.shape[0]):
        h = torch.zeros_like(k)
        h[i] = 1e-6 * k[i]

        def f(kk):
            return float(_mse(_run(s0, kk, train)[0], q_obs, q_obs.numel()))

        out.append((f(k + h) - f(k - h)) / (2 * float(h[i, 0])))
    return torch.tensor(out, dtype=torch.float64)


@pytest.mark.parametrize("seed", [0, 2])
def test_slow_reservoir_propagated_gradient_is_exact(seed):
    cycle, train, q_obs = _case(cv=0.1, seed=seed)
    exact = _finite_differences(K0, cycle, train, q_obs)
    truncated = _block_gradient(K0, cycle, train, q_obs, corrected=False)
    equilibrium_only = _block_gradient(K0, cycle, train, q_obs, corrected=True)
    propagated = _propagated_gradient(K0, cycle, train, q_obs, "equilibrium")
    err = {name: float(((g - exact).abs() / exact.abs()).max()) for name, g in (("tronque", truncated), ("equilibre", equilibrium_only), ("propage", propagated))}
    print(f"graine {seed} : exact {exact.tolist()} ; erreur relative maximale {err}")
    assert err["propage"] < 1e-3
    assert err["equilibre"] > 0.1
    # Départ fixe, indépendant des paramètres : J_0 = 0 et le gradient exact est celui d'un état initial figé.
    s0 = _equilibrium(K0, cycle).detach()
    exact_fixed = _finite_differences_fixed_start(K0, s0, train, q_obs)
    propagated_fixed = _propagated_gradient(K0, cycle, train, q_obs, "zero", start_state=s0)
    assert float(((propagated_fixed - exact_fixed).abs() / exact_fixed.abs()).max()) < 1e-3


# -- Second banc : HydroModel sur le petit domaine fabriqué ------------------------------------------
def test_model_propagated_gradient_approaches_the_full_series_gradient(monkeypatch):
    """Contre les différences finies de la perte de la série entière (équilibre recalculé) : direction meilleure que le gradient tronqué, signes justes. La comparaison fine avec la correction par l'équilibre se fait contre (B') dans le banc de la sonde, où les deux côtés ont les mêmes états détachés."""
    model, case, q_obs, log_m, exact = _reference(monkeypatch)
    truncated, _ = _trainer_gradient(model, case, q_obs, log_m)
    _with(monkeypatch, **SETTINGS, **{"trainer.equilibrium_gradient": True})
    equilibrium_only, _ = _trainer_gradient(model, case, q_obs, log_m)
    _with(monkeypatch, **SETTINGS, **{"trainer.equilibrium_gradient": False, "trainer.propagated_state_gradient": True})
    propagated, trainer = _trainer_gradient(model, case, q_obs, log_m)
    print(f"exact {exact.tolist()} tronque {truncated.tolist()} equilibre {equilibrium_only.tolist()} propage {propagated.tolist()} ; cosinus {_cosine(truncated, exact):.4f}, {_cosine(equilibrium_only, exact):.4f}, {_cosine(propagated, exact):.4f}")
    assert bool(torch.isfinite(propagated).all())
    assert bool((torch.sign(propagated) == torch.sign(exact)).all())
    # R694 reproduit sur le poste le 2026-12-18 : 0,9999 propagé contre 0,9993 équilibre ; le cas actuel donne 0,99927 contre 0,99995. L'ordre fin des deux corrections se juge contre (B') dans le test sonde, pas contre ces différences finies.
    assert _cosine(propagated, exact) > _cosine(truncated, exact)
    assert float((propagated - exact).norm()) < 0.3 * float((truncated - exact).norm())


def test_probe_propagated_matches_the_series(tmp_path, monkeypatch):
    """Sonde à poids figés, perte quadratique, départ à l'équilibre, trois blocs : (A') rejoint (B') de la série entière, même départ, où (A) s'en écarte."""
    import numpy as np

    from meandre.probes.block_vs_series import run_probe
    from meandre.training.loss import HydroLoss
    from meandre.training.trainer import Trainer, TrainingConfig, TrainingData
    from tests.test_equilibrium_gradient import CYCLE, MASK, N_CYCLES, _model_case

    _with(monkeypatch, **SETTINGS, **{"trainer.propagated_state_gradient": True, "trainer.step_per_block": True, "probe.block_vs_series_by_term": False})
    model, case = _model_case()
    with torch.no_grad():
        model.spatial_encoder.multipliers = {"theta_wp_3": torch.tensor(1.16), "Z2": torch.tensor(0.86)}
        q_obs = model.simulate(**case)[0][CYCLE:, MASK].clone()
        model.spatial_encoder.multipliers = None
    model, case = _model_case()
    end = N_CYCLES * CYCLE
    data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=MASK, station_idx=torch.tensor([1, 3, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(CYCLE, end), val_slice=slice(end - CYCLE, end))
    cfg = TrainingConfig(lr=0.0, n_epochs=1, chunk_steps=CYCLE, spinup_steps=CYCLE, warm_spinup_steps=0, warmup_epochs=0, burn_in_days=0, burn_in_first_days=0, chunk_anchor_doy=1, chunk_anchor_jitter_days=1, grad_clip=1e12)

    class SquaredError(HydroLoss):
        def forward(self, q_obs, q_sim, station_mask, **kwargs):
            return ((q_sim[:, station_mask] - q_obs) ** 2).mean(), {}

    out = run_probe(Trainer(model, SquaredError(), train_data=data, val_data=data, config=cfg), str(tmp_path / "sonde.npz"))
    a, ap, bp = out["A_total"], out["A_prime_total"], out["B_prime_total"]

    def cos(u, v):
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    print(f"cosinus (A)/(B') {cos(a, bp):.4f}, (A')/(B') {cos(ap, bp):.6f}")
    assert cos(ap, bp) > 0.9999
    assert cos(a, bp) < 0.5
    significant = np.abs(bp) > 1e-2 * np.abs(bp).max()
    assert float(np.max(np.abs(ap - bp)[significant] / np.abs(bp)[significant])) < 0.05
    assert int((ap * bp < 0).sum()) == 0


def test_settings_exclude_each_other(monkeypatch):
    model, case, q_obs, log_m, _ = _reference(monkeypatch)
    _with(monkeypatch, **SETTINGS, **{"trainer.propagated_state_gradient": True, "trainer.equilibrium_gradient": True})
    with pytest.raises(ValueError, match="s'excluent"):
        _trainer_gradient(model, case, q_obs, log_m)


def _load_base_trainer(directory):
    root = Path(__file__).resolve().parents[1]
    try:
        source = subprocess.run(["git", "show", f"{BASE_COMMIT}:meandre/training/trainer.py"], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {BASE_COMMIT} introuvable")
    path = directory / "trainer_base_propagated.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("trainer_base_propagated", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Trainer


def test_setting_off_training_is_bit_identical(tmp_path, monkeypatch):
    """Colonne d'Hydrotel, départ à l'équilibre, un pas par bloc, deux époques : mêmes poids au bit près que le commit de base."""
    from meandre.training.loss import HydroLoss
    from meandre.training.trainer import Trainer, TrainingConfig, TrainingData
    from tests.test_equilibrium_gradient import CYCLE, MASK, N_CYCLES, _model_case

    _with(monkeypatch, **SETTINGS, **{"trainer.step_per_block": True})

    class SquaredError(HydroLoss):
        def forward(self, q_obs, q_sim, station_mask, **kwargs):
            return ((q_sim[:, station_mask] - q_obs) ** 2).mean(), {}

    out = []
    for trainer_class in (_load_base_trainer(tmp_path), Trainer):
        model, case = _model_case()
        with torch.no_grad():
            q_obs = 1.2 * model.simulate(**case)[0][CYCLE:, MASK].clone()
        torch.manual_seed(0)
        model, case = _model_case()
        end = N_CYCLES * CYCLE
        data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=MASK, station_idx=torch.tensor([1, 3, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(CYCLE, end), val_slice=slice(end - CYCLE, end))
        cfg = TrainingConfig(lr=1e-2, n_epochs=2, chunk_steps=CYCLE, spinup_steps=CYCLE, warm_spinup_steps=0, warmup_epochs=0, burn_in_days=0, burn_in_first_days=0, chunk_anchor_doy=1, chunk_anchor_jitter_days=1, tbptt_steps=20)
        trainer = trainer_class(model, SquaredError(), train_data=data, val_data=data, config=cfg)
        for epoch in range(2):
            trainer._cur_epoch = epoch
            trainer._train_epoch()
        out.append({n: p.detach().clone() for n, p in model.named_parameters()})
    moved = _model_case()[0]
    assert any(not torch.equal(out[1][n], p) for n, p in moved.named_parameters()), "l'entrainement n'a rien deplace"
    for name, value in out[0].items():
        assert torch.equal(value, out[1][name]), name
