"""Bancs de la colonne à lois apprises (trois stocks : zone racinaire, versant, nappe).

Ils valent pour des poids QUELCONQUES : la conservation de la masse, la borne de l'évapotranspiration et la restitution d'un prélèvement doivent tenir par construction, avant tout apprentissage.
"""
import math

import pytest
import torch

from meandre.vertical.learned_column import LearnedColumn, LearnedColumnConfig

N_NODES = 7
YEARS = 25


def _config(**kw):
    base = dict(n_columns=4, latent_dim=8, hidden=16, n_monotone=4, capacity_mm=(50.0, 200.0, 1000.0), forcing_scale_mm=10.0, temperature_scale_c=10.0)
    base.update(kw)
    return LearnedColumnConfig(**base)


def _forcing(days, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(days, dtype=torch.float64)
    season = torch.sin(2.0 * math.pi * (t - 110.0) / 365.0)
    wet = (torch.rand(days, N_NODES, generator=g, dtype=torch.float64) < 0.35).double()
    apport = wet * torch.distributions.Exponential(torch.tensor(1.0 / 8.0, dtype=torch.float64)).sample((days, N_NODES))
    etp = (2.0 + 2.0 * season)[:, None].clamp(min=0.0).expand(days, N_NODES).clone()
    temp = (4.0 + 15.0 * season)[:, None].expand(days, N_NODES).clone()
    return apport, etp, temp


def _model(seed=1, **kw):
    torch.manual_seed(seed)
    m = LearnedColumn(_config(**kw)).double()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.5)
    latent = torch.randn(N_NODES, m.config.latent_dim, dtype=torch.float64)
    return m, latent


def test_the_water_balance_closes_to_numerical_precision():
    m, latent = _model()
    apport, etp, temp = _forcing(365 * YEARS)
    pumping = torch.full_like(apport, 0.3)
    state = m.initial_state(N_NODES, dtype=torch.float64)
    start = m.total_storage(state)
    out, state = m.run(state, apport, etp, temp, latent, pumping)
    end = m.total_storage(state)
    inflow = apport.sum(0)
    outflow = (out["q_fast"] + out["q_interflow"] + out["q_base"] + out["etr"] + out["pumping_taken"]).sum(0)
    assert torch.allclose(inflow - outflow, end - start, rtol=0.0, atol=1e-8 * float(inflow.detach().max()))


def test_actual_evapotranspiration_never_exceeds_the_potential_and_no_store_goes_negative():
    m, latent = _model(seed=2)
    apport, etp, temp = _forcing(365 * 5, seed=3)
    pumping = torch.full_like(apport, 5.0)
    out, state = m.run(m.initial_state(N_NODES, dtype=torch.float64), apport, etp, temp, latent, pumping, keep_states=True)
    assert bool((out["etr"] <= etp + 1e-12).all())
    assert bool((out["storage"] >= 0.0).all())
    for k in ("q_fast", "q_interflow", "q_base", "etr", "pumping_taken", "recharge"):
        assert bool((out[k] >= 0.0).all()), k


def test_a_groundwater_withdrawal_is_taken_from_the_streamflow_and_evaporation_in_full():
    m, latent = _model(seed=4)
    apport, etp, temp = _forcing(365 * YEARS, seed=5)
    pumping = torch.full_like(apport, 0.2)
    s0 = m.initial_state(N_NODES, dtype=torch.float64)
    ref, ref_state = m.run(s0, apport, etp, temp, latent, torch.zeros_like(apport))
    pumped, pumped_state = m.run(s0, apport, etp, temp, latent, pumping)
    taken = pumped["pumping_taken"].sum(0)
    lost = sum((ref[k] - pumped[k]).sum(0) for k in ("q_fast", "q_interflow", "q_base", "etr"))
    drawdown = m.total_storage(ref_state) - m.total_storage(pumped_state)
    assert torch.allclose(lost + drawdown, taken, atol=1e-8 * float(taken.detach().max()))
    # Ce qui n'a pu être pris (nappe vide) est rendu par la sortie ; on ne prend jamais plus que l'imposé.
    assert bool((taken <= pumping.sum(0) + 1e-9).all()) and float(taken.sum()) > 0.0


def test_two_chained_blocks_equal_the_continuous_run():
    m, latent = _model(seed=6)
    apport, etp, temp = _forcing(400, seed=7)
    pumping = torch.full_like(apport, 0.1)
    s0 = m.initial_state(N_NODES, dtype=torch.float64)
    full, _ = m.run(s0, apport, etp, temp, latent, pumping)
    a, s1 = m.run(s0, apport[:150], etp[:150], temp[:150], latent, pumping[:150])
    b, _ = m.run(s1, apport[150:], etp[150:], temp[150:], latent, pumping[150:])
    for k in ("q_fast", "q_interflow", "q_base", "etr"):
        # Le réseau des lois s'évalue par lots de tailles différentes : écart d'arrondi seulement.
        assert torch.allclose(torch.cat([a[k], b[k]]), full[k], rtol=0.0, atol=1e-12), k


def test_each_drainage_fraction_does_not_decrease_when_its_store_rises():
    m, latent = _model(seed=8)
    s = torch.linspace(0.0, 5.0, 200, dtype=torch.float64)
    for gate in ("root", "hillslope", "groundwater"):
        f = m.drain_fraction_curve(gate, latent[0], s, etp=2.0, temp=10.0, apport=5.0)
        assert bool((f[1:] >= f[:-1] - 1e-12).all()), gate
        assert bool(((f >= 0.0) & (f <= 1.0)).all()), gate


def test_the_learned_column_has_gradients_for_every_parameter():
    m, latent = _model(seed=9)
    m = m.float()
    apport, etp, temp = (x.float() for x in _forcing(200, seed=10))
    latent = latent.float().requires_grad_(True)
    out, _ = m.run(m.initial_state(N_NODES), apport, etp, temp, latent, torch.zeros_like(apport))
    (out["q_fast"] + out["q_interflow"] + out["q_base"]).sum().backward()
    assert latent.grad is not None and bool(torch.isfinite(latent.grad).all())
    for name, p in m.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), name
