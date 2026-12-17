"""Banc du gradient de l'état d'équilibre (`trainer.equilibrium_gradient`), écrit le 2026-11-30 (registre R690).

Premier banc : trois réservoirs linéaires lents, de constantes de temps de 2,5 à 12 ans, sous un forçage saisonnier, partent de leur équilibre périodique ; la perte est l'écart quadratique au débit d'un réservoir plus rapide, majoré de 10 %, sur douze années. Le gradient exact est celui des différences finies sur la simulation continue, l'équilibre étant recalculé à chaque perturbation. Le gradient par blocs d'un an, état détaché, est faux de signe et cent fois trop fort : il croit qu'un réservoir qui se vide plus vite donne plus d'eau, faute de voir que son stock baisse. Le gradient corrigé par le théorème des fonctions implicites retrouve le gradient exact sous un climat périodique, et son signe sous un climat dont la pluie annuelle varie de 10 %. Entraîné par Adam avec un pas par bloc, le gradient tronqué vide les stocks et double la perte de la série entière ; le gradient corrigé la fait baisser et le stock d'équilibre cesse de dériver.

Second banc : le petit domaine fabriqué des tests d'intégration (HydroModel, colonne d'Hydrotel), trois années, blocs d'un an. Réglage éteint, l'entraîneur ne touche pas à l'état ; allumé, le gradient est fini et sa direction se rapproche de celle des différences finies de la perte de la série entière, par rapport aux multiplicateurs logarithmiques de deux sorties du champ.
"""
import math

import pytest
import torch

from meandre.training.equilibrium_gradient import adjoint, field_gradient, node_jacobians
from meandre.utils import settings

YEAR = 365
# Tolérances du banc : climat périodique, l'équilibre est exactement l'état de chaque bloc.
TOL_PERIODIC = 1e-3


def _forcing(n_years, n, cv, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n_years * YEAR)
    p = 2.0 * (1 + 0.9 * torch.sin(2 * math.pi * t / YEAR))[:, None].repeat(1, n).double()
    if cv:
        p = p * (1 + cv * torch.randn(n_years, n, generator=g, dtype=torch.float64)).repeat_interleave(YEAR, 0)
    return p


def _run(s, k, p):
    """Réservoir linéaire dS/dt = P − kS intégré exactement jour par jour ; débit = P − ΔS. k (n, 1) en 1/jour."""
    a = torch.exp(-k[:, 0])
    t = torch.arange(p.shape[0], dtype=p.dtype)
    e = t[:, None] - t[None, :]
    m = torch.where((e >= 0)[..., None], a ** e.clamp(min=0)[..., None], torch.zeros((), dtype=p.dtype))
    u = p * (1 - a) / k[:, 0]
    s_next = torch.einsum("tsn,sn->tn", m, u) + a ** (t[:, None] + 1) * s
    s_prev = torch.cat([s[None], s_next[:-1]])
    return p - (s_next - s_prev), s_next[-1]


def _equilibrium(k, cycle):
    _, c = _run(torch.zeros(k.shape[0], dtype=k.dtype), k, cycle)
    return c / (1 - torch.exp(-YEAR * k[:, 0]))


def _mse(q, q_obs, n):
    return ((q - q_obs) ** 2).sum() / n


def _case(cv, seed=0, n_years=12):
    p = _forcing(n_years + 1, 3, cv, seed)
    cycle, train = p[:YEAR], p[YEAR:]
    k_obs = torch.tensor([[1 / (3 * YEAR)], [1 / (5 * YEAR)], [1 / (8 * YEAR)]], dtype=torch.float64)
    with torch.no_grad():
        q_obs, _ = _run(_equilibrium(k_obs, cycle), k_obs, train)
    return cycle, train, 1.1 * q_obs


K0 = torch.tensor([[1 / (6 * YEAR)], [1 / (2.5 * YEAR)], [1 / (12 * YEAR)]], dtype=torch.float64)


def _finite_differences(k, cycle, train, q_obs):
    out = []
    for i in range(k.shape[0]):
        h = torch.zeros_like(k)
        h[i] = 1e-6 * k[i]

        def f(kk):
            return float(_mse(_run(_equilibrium(kk, cycle), kk, train)[0], q_obs, q_obs.numel()))

        out.append((f(k + h) - f(k - h)) / (2 * float(h[i, 0])))
    return torch.tensor(out, dtype=torch.float64)


def _cycle_jacobians(k, cycle):
    s0 = _equilibrium(k, cycle).detach().requires_grad_(True)
    p = k.clone().requires_grad_(True)
    _, end = _run(s0, p, cycle)
    a, b, _ = node_jacobians([end], [s0], p)
    return a, b


def _block_gradient(k, cycle, train, q_obs, corrected):
    kk = k.clone().requires_grad_(True)
    s = _equilibrium(k, cycle).detach()
    grad = torch.zeros_like(k)
    if corrected:
        a, b = _cycle_jacobians(k, cycle)
    for y in range(train.shape[0] // YEAR):
        leaf = s.clone().requires_grad_(True)
        q, s_next = _run(leaf, kk, train[y * YEAR:(y + 1) * YEAR])
        g_k, g_s = torch.autograd.grad(_mse(q, q_obs[y * YEAR:(y + 1) * YEAR], q_obs.numel()), [kk, leaf])
        grad = grad + g_k
        if corrected:
            lam, _, converged = adjoint(a, g_s[:, None], 500, 1e-12)
            assert converged
            grad = grad + field_gradient(b, lam)
        s = s_next.detach()
    return grad[:, 0]


def test_default_is_off():
    assert settings.get("trainer.equilibrium_gradient") is False
    assert settings.get("trainer.equilibrium_gradient_states") == "theta1,theta2,theta3,S_gw"
    assert settings.get("trainer.equilibrium_gradient_iterations") == 200
    assert settings.get("trainer.equilibrium_gradient_tolerance") == 1e-4


def test_adjoint_is_the_inverse_of_one_minus_a_transposed():
    torch.manual_seed(0)
    a = 0.3 * torch.rand(5, 3, 3, dtype=torch.float64)
    g = torch.randn(5, 3, dtype=torch.float64)
    lam, _, converged = adjoint(a, g, 500, 1e-14)
    exact = torch.linalg.solve(torch.eye(3, dtype=torch.float64) - a.transpose(1, 2), g[..., None])[..., 0]
    assert converged
    torch.testing.assert_close(lam, exact)


def test_periodic_climate_corrected_gradient_is_exact_truncated_is_not():
    cycle, train, q_obs = _case(cv=0.0)
    exact = _finite_differences(K0, cycle, train, q_obs)
    truncated = _block_gradient(K0, cycle, train, q_obs, corrected=False)
    corrected = _block_gradient(K0, cycle, train, q_obs, corrected=True)
    # Le gradient par blocs se trompe de plus d'un facteur cent, et de signe sur le deuxième réservoir.
    assert float(((truncated - exact).abs() / exact.abs()).min()) > 100.0
    assert bool((torch.sign(truncated) != torch.sign(exact)).any())
    assert float(((corrected - exact).abs() / exact.abs()).max()) < TOL_PERIODIC


@pytest.mark.parametrize("seed", [0, 2])
def test_variable_climate_corrected_gradient_keeps_the_sign(seed):
    """Pluie annuelle variant de 10 % : l'état d'entrée des blocs n'est plus l'équilibre du cycle ; le gradient corrigé garde le signe et son erreur est au moins dix fois plus petite que celle du gradient tronqué."""
    cycle, train, q_obs = _case(cv=0.1, seed=seed)
    exact = _finite_differences(K0, cycle, train, q_obs)
    truncated = _block_gradient(K0, cycle, train, q_obs, corrected=False)
    corrected = _block_gradient(K0, cycle, train, q_obs, corrected=True)
    assert bool((torch.sign(corrected) == torch.sign(exact)).all())
    assert float((corrected - exact).norm()) < 0.1 * float((truncated - exact).norm())


def _train(corrected, epochs, lr=0.01, cv=0.1, seed=0):
    """Adam, un pas par bloc d'un an, sur le logarithme de k ; équilibre recalculé à chaque époque, comme l'entraînement du territoire. Rend, par époque, la perte de la série entière et le stock d'équilibre moyen."""
    cycle, train, q_obs = _case(cv, seed)
    log_k = torch.log(K0).clone().requires_grad_(True)
    opt = torch.optim.Adam([log_k], lr=lr)
    history = []
    for _ in range(epochs):
        k = torch.exp(log_k.detach())
        s = _equilibrium(k, cycle).detach()
        history.append((float(_mse(_run(s, k, train)[0], q_obs, q_obs.numel())), float(s.mean())))
        if corrected:
            a, b = _cycle_jacobians(k, cycle)
        for y in range(train.shape[0] // YEAR):
            opt.zero_grad()
            kk = torch.exp(log_k)
            leaf = s.clone().requires_grad_(True)
            q, s_next = _run(leaf, kk, train[y * YEAR:(y + 1) * YEAR])
            _mse(q, q_obs[y * YEAR:(y + 1) * YEAR], q_obs.numel()).backward()
            if corrected:
                lam, _, _ = adjoint(a, leaf.grad[:, None], 500, 1e-12)
                log_k.grad += field_gradient(b, lam) * kk.detach()
            opt.step()
            s = s_next.detach()
    return history


def test_training_with_the_truncated_gradient_empties_the_stock_and_the_corrected_one_does_not():
    truncated = _train(corrected=False, epochs=40)
    corrected = _train(corrected=True, epochs=40)
    loss0, stock0 = truncated[0]
    # Tronqué : la perte de la série entière se dégrade et le stock d'équilibre fond.
    assert truncated[-1][0] > 1.5 * loss0
    assert truncated[-1][1] < 0.2 * stock0
    # Corrigé : la perte baisse et le stock ne dérive plus en fin d'entraînement.
    assert corrected[-1][0] < 0.7 * loss0
    assert abs(corrected[-1][1] - corrected[-2][1]) < 0.01 * corrected[-1][1]


# -- Second banc : HydroModel sur le petit domaine fabriqué ------------------------------------------
CYCLE = 30  # jours d'un « an » fabriqué : forçage périodique, plus court qu'une année pour que le banc tienne en secondes
N_CYCLES = 4  # un cycle de mise en régime, trois blocs d'entraînement
DEEP_TAU_DAYS = 150.0  # vidange latérale de la couche 3 au-dessus du point de flétrissement
RAIN_SCALE = 0.6  # pluie réduite : un sol saturé oublie son état d'entrée et n'a plus de mémoire
FIELDS = ("theta_wp_3", "Z2")  # seuil de vidange de la couche 3 et épaisseur de la couche 2 : les deux sorties auxquelles le débit du banc répond le plus


def _with(monkeypatch, **values):
    original = settings.get

    def get(key, *a, **k):
        return values[key] if key in values else original(key, *a, **k)

    monkeypatch.setattr(settings, "get", get)


def _model_case():
    from meandre.model import HydroModel
    from meandre.probes.field_outputs import synthetic_case
    from meandre.vertical import soil_processes

    torch.manual_seed(0)
    model = HydroModel(n_nodes=6, n_forcing=6, use_temperature=False, column_mode="hydrotel")
    # Départ à froid proche de l'équilibre : moins de cycles de mise à l'équilibre.
    model.column_theta_init_frac = 0.3
    model.vertical_column.declare_soil_profile(soil_processes.from_toml({"layers": 3, "process": [
        {"layer": 2, "kind": "lateral", "form": "BASE_THRESH_POWER", "tau_days": 5.0},
        {"layer": 3, "kind": "lateral", "form": "BASE_THRESH_POWER", "tau_days": DEEP_TAU_DAYS, "threshold": "wilting_point"}]}))
    case = synthetic_case(n_days=CYCLE)
    # Températures positives : un sol gelé renverrait toute la pluie au ruissellement et le débit ne dépendrait plus du sol.
    temperature = 12.0 - 6.0 * torch.cos(2 * math.pi * torch.arange(CYCLE) / CYCLE)
    case["forcing"][:, :, 0] *= RAIN_SCALE
    case["forcing"][:, :, 1] = temperature[:, None] - 4.0
    case["forcing"][:, :, 2] = temperature[:, None] + 4.0
    g = torch.Generator().manual_seed(1)
    # Pluie de chaque cycle majorée ou minorée de 10 % : l'état d'entrée des blocs n'est pas exactement l'équilibre.
    factor = (1 + 0.1 * torch.randn(N_CYCLES, generator=g)).repeat_interleave(CYCLE)
    forcing = case["forcing"].repeat(N_CYCLES, 1, 1)
    forcing[:, :, 0] *= factor[:, None]
    case.update(forcing=forcing, day_of_year=torch.arange(N_CYCLES * CYCLE) % CYCLE + 1)
    from meandre.routing.withdrawals import WithdrawalData
    case["withdrawals"] = WithdrawalData.zeros(N_CYCLES * CYCLE, 6)
    return model, case


SETTINGS = {"column.equilibrium_start_days": CYCLE, "column.equilibrium_start_tolerance_mm": 0.1, "column.equilibrium_start_max_cycles": 300, "column.n_substeps": 24}  # 24 sous-pas : la boucle du sol plafonne un sous-pas a une heure quand il pleut ; en dessous, la pluie du temps non traite ruisselle et le debit ne depend plus du sol
MASK = torch.tensor([False, True, False, True, False, True])


def _set_log_multipliers(model, log_m):
    model.spatial_encoder.multipliers = {f: torch.exp(v) for f, v in zip(FIELDS, log_m)}


def _full_series_loss(model, case, q_obs, log_m):
    _set_log_multipliers(model, log_m)
    with torch.no_grad():
        q = model.simulate(**case)[0]
    return float(((q[CYCLE:, MASK] - q_obs) ** 2).mean())


def _trainer_gradient(model, case, q_obs, log_m):
    from meandre.training.loss import HydroLoss
    from meandre.training.trainer import Trainer, TrainingConfig, TrainingData

    class SquaredError(HydroLoss):
        def forward(self, q_obs, q_sim, station_mask, **kwargs):
            return ((q_sim[:, station_mask] - q_obs) ** 2).mean(), {}

    # Multiplicateurs en feuilles valant exp(log m) : au point log m = 0, leur gradient est celui du logarithme. Une exponentielle calculée une fois serait partagée par les blocs et libérée par la première rétropropagation.
    leaves = [torch.exp(v).detach().requires_grad_(True) for v in log_m]
    model.spatial_encoder.multipliers = dict(zip(FIELDS, leaves))
    end = N_CYCLES * CYCLE
    data = TrainingData(forcing=case["forcing"], q_obs=q_obs, station_mask=MASK, station_idx=torch.tensor([1, 3, 5]), graph=case["graph"], node_coords=case["node_coords"], territorial=case["territorial"], withdrawals=case["withdrawals"], day_of_year=case["day_of_year"], train_slice=slice(CYCLE, end), val_slice=slice(end - CYCLE, end))
    cfg = TrainingConfig(lr=0.0, n_epochs=1, chunk_steps=CYCLE, spinup_steps=CYCLE, warm_spinup_steps=0, warmup_epochs=0, burn_in_days=0, burn_in_first_days=0, chunk_anchor_doy=1, chunk_anchor_jitter_days=1, grad_clip=1e12)
    trainer = Trainer(model, SquaredError(), train_data=data, val_data=data, config=cfg)
    trainer._train_epoch()
    return torch.stack([v.grad * torch.exp(v.detach()) for v in leaves]), trainer


def _reference(monkeypatch):
    _with(monkeypatch, **SETTINGS)
    model, case = _model_case()
    log_m = [torch.tensor(0.0), torch.tensor(0.0)]
    _set_log_multipliers(model, [torch.tensor(0.15), torch.tensor(-0.15)])
    with torch.no_grad():
        q_obs = model.simulate(**case)[0][CYCLE:, MASK].clone()
    h = 1e-2
    exact = []
    for i in range(len(FIELDS)):
        up = [v + (h if j == i else 0.0) for j, v in enumerate(log_m)]
        down = [v - (h if j == i else 0.0) for j, v in enumerate(log_m)]
        exact.append((_full_series_loss(model, case, q_obs, up) - _full_series_loss(model, case, q_obs, down)) / (2 * h))
    return model, case, q_obs, log_m, torch.tensor(exact)


def _cosine(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def test_model_corrected_direction_approaches_the_full_series_gradient(monkeypatch):
    model, case, q_obs, log_m, exact = _reference(monkeypatch)
    truncated, _ = _trainer_gradient(model, case, q_obs, log_m)
    _with(monkeypatch, **SETTINGS, **{"trainer.equilibrium_gradient": True})
    corrected, trainer = _trainer_gradient(model, case, q_obs, log_m)
    print(f"exact {exact.tolist()} tronque {truncated.tolist()} corrige {corrected.tolist()} cosinus {_cosine(truncated, exact):.3f} -> {_cosine(corrected, exact):.3f}")
    assert bool(torch.isfinite(corrected).all())
    assert trainer._eq_stats["blocks"] == N_CYCLES - 1
    assert _cosine(corrected, exact) > _cosine(truncated, exact)
    assert float((corrected - exact).norm()) < float((truncated - exact).norm())


def test_model_jacobians_are_the_same_with_segment_recompute(monkeypatch):
    """Les rétropropagations successives à travers le cycle passent par le recalcul par segments (compute.gradient_segments) sans changer A ni B."""
    from meandre.training.equilibrium_gradient import EquilibriumJacobians

    values = dict(SETTINGS)
    _with(monkeypatch, **values)
    model, case = _model_case()
    model.keep_equilibrium_point = True
    with torch.no_grad():
        model.simulate(**{**case, "forcing": case["forcing"][:CYCLE], "day_of_year": case["day_of_year"][:CYCLE], "withdrawals": case["withdrawals"].slice(0, CYCLE)})
    point = model.__dict__.pop("equilibrium_point")
    out = []
    for segments in (0, 7):
        _with(monkeypatch, **values, **{"compute.gradient_segments": segments})
        jac = EquilibriumJacobians(model, point, ["theta1", "theta2", "theta3", "S_gw"])
        out.append((jac.A, jac.B, jac.passing))
    assert out[0][2] == [False, False, False, True], "S_gw ne fait que traverser le cycle sans nappe : il doit être écarté"
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    # Mémoire du banc : une part notable de l'état survit à un cycle, sinon la correction ne se verrait pas.
    assert float(torch.linalg.eigvals(out[0][0]).abs().amax(dim=1).median()) > 0.5
