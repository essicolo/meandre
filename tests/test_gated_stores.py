"""Banc des stocks conservatifs commandés par un réseau récurrent : bilan, bornes, loi de la nappe, pompage, continuité. Poids aléatoires, aucun entraînement."""
import dataclasses
import math

import pytest
import torch

from meandre.vertical.gated_stores import GROUNDWATER, HILLSLOPE, GatedStores, GatedStoresConfig

DAYS = 25 * 365
NODES = 6
CONFIG = GatedStoresConfig(n_forcing=4, n_static=5, hidden=8, latent_dim=4, static_hidden=8, n_monotone=3, root_capacity_mm=150.0, hillslope_capacity_mm=50.0, hillslope_max_residence_days=10.0, groundwater_exponent=2.0, groundwater_storage_ref_mm=100.0, groundwater_baseflow_ref_mm_day=0.5, groundwater_rate_log_range=math.log(30.0), capacity_log_range=math.log(5.0), temperature_scale_c=5.0)


@pytest.fixture(scope="module")
def case():
    torch.manual_seed(3)
    torch.set_default_dtype(torch.float64)
    model = GatedStores(CONFIG).double()
    for p in model.parameters():  # poids aléatoires assez grands pour que toutes les portes bougent
        torch.nn.init.normal_(p, std=0.5)
    day = torch.arange(DAYS, dtype=torch.float64)[:, None]
    season = torch.cos(2.0 * math.pi * (day - 200.0) / 365.0)
    temp = 5.0 + 15.0 * season + torch.randn(DAYS, NODES) * 4.0
    precip = torch.clamp(torch.randn(DAYS, NODES) * 6.0 - 2.0, min=0.0)
    etp = torch.clamp(2.0 + 2.5 * season, min=0.0).expand(DAYS, NODES).clone()
    forcing = torch.stack([precip / 5.0, temp / 10.0, etp / 3.0, season.expand(DAYS, NODES)], dim=-1)
    static = torch.randn(NODES, CONFIG.n_static)
    with torch.no_grad():
        laws = model.static_laws(static)
        gates = model.gate_terms(forcing, laws.latent)
    yield model, precip, temp, etp, gates, laws
    torch.set_default_dtype(torch.float32)


def simulate(case, pumping=None, keep_states=False, start=None):
    model, precip, temp, etp, gates, laws = case
    pumping = torch.zeros_like(precip) if pumping is None else pumping
    state = model.initial_state(NODES, dtype=precip.dtype) if start is None else start
    with torch.no_grad():
        return model.run(state, precip, temp, etp, gates, laws, pumping, keep_states=keep_states)


def test_balance_closes_over_25_years(case):
    _, precip, _, _, _, _ = case
    pumping = torch.full_like(precip, 0.2)
    out, end = simulate(case, pumping)
    left = out["q_fast"] + out["q_interflow"] + out["q_base"] + out["etr"] + out["pumping_taken"]
    residual = precip.sum(0) - left.sum(0) - end.sum(-1)
    assert float(residual.abs().max()) < 1e-8 * float(precip.sum(0).max())


def test_bounds_hold_every_day(case):
    _, _, _, etp, _, _ = case
    out, _ = simulate(case, keep_states=True)
    assert bool((out["etr"] <= etp + 1e-12).all())
    assert bool((out["storage"] >= 0.0).all())
    for k in ("q_fast", "q_interflow", "q_base", "etr", "recharge", "melt", "snowfall"):
        assert bool((out[k] >= 0.0).all()), k


def test_groundwater_recession_is_the_analytical_one(case):
    model, _, _, _, _, laws = case
    storage = torch.full((NODES,), 300.0)
    start = storage.clone()
    days = 200
    for _ in range(days):
        storage = model.groundwater_step(storage, laws.groundwater_rate)
    exact = start / (1.0 + laws.groundwater_rate * start * days)  # n = 2 : S(t) = S0 / (1 + c S0 t)
    assert torch.allclose(storage, exact, rtol=1e-10)


def test_constant_pumping_comes_out_of_baseflow(case):
    """Un pompage constant est rendu, à terme, par une baisse égale du débit de base : les portes ne le voient pas, la nappe est le seul chemin."""
    _, precip, _, _, _, _ = case
    rate = 0.05
    base, end_base = simulate(case)
    pumped, end_pumped = simulate(case, torch.full_like(precip, rate))
    taken = pumped["pumping_taken"].sum(0)
    deficit = (base["q_base"] - pumped["q_base"]).sum(0)
    storage_gap = (end_base - end_pumped)[:, GROUNDWATER]
    assert torch.allclose(deficit + storage_gap, taken, rtol=1e-9, atol=1e-9)
    for k in ("q_fast", "q_interflow", "etr", "recharge", "melt"):
        assert torch.equal(base[k], pumped[k]), k
    served = taken > 0.9 * rate * DAYS  # tronçons dont la nappe a servi presque tout le pompage
    assert bool(served.any())
    last = slice(DAYS - 5 * 365, DAYS)
    late_deficit = (base["q_base"][last] - pumped["q_base"][last]).mean(0)[served]
    assert bool(((late_deficit / rate - 1.0).abs() < 0.1).all())


def test_hillslope_empties_at_least_at_its_floor(case):
    model, precip, temp, etp, gates, laws = case
    dry = torch.zeros(60, NODES)
    start = torch.zeros(NODES, 4)
    start[:, HILLSLOPE] = 40.0
    with torch.no_grad():
        out, _ = model.run(start, dry, temp[:60], dry, gates[:60], laws, dry, keep_states=True)
    bound = 40.0 * (1.0 - 1.0 / CONFIG.hillslope_max_residence_days) ** torch.arange(1, 61, dtype=torch.float64)
    assert bool((out["storage"][:, :, HILLSLOPE] <= bound[:, None] + 1e-12).all())


def test_two_blocks_equal_one_run(case):
    model, precip, temp, etp, gates, laws = case
    whole, end = simulate(case)
    cut = DAYS // 2
    zero = torch.zeros_like(precip)
    with torch.no_grad():
        first, mid = model.run(model.initial_state(NODES, dtype=precip.dtype), precip[:cut], temp[:cut], etp[:cut], gates[:cut], laws, zero[:cut])
        second, end2 = model.run(mid, precip[cut:], temp[cut:], etp[cut:], gates[cut:], laws, zero[cut:])
    assert torch.equal(end, end2)
    assert torch.equal(whole["q_base"], torch.cat([first["q_base"], second["q_base"]]))


def test_gradient_finite_when_pumping_empties_the_store():
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    model = GatedStores(CONFIG)
    days, nodes = 200, 4
    precip = torch.zeros(days, nodes)
    temp = torch.full((days, nodes), 15.0)
    etp = torch.full((days, nodes), 3.0)
    forcing = torch.randn(days, nodes, CONFIG.n_forcing)
    laws = model.static_laws(torch.randn(nodes, CONFIG.n_static))
    gates = model.gate_terms(forcing, laws.latent)
    start = model.initial_state(nodes)
    start[:, GROUNDWATER] = 5.0
    out, end = model.run(start, precip, temp, etp, gates, laws, torch.full((days, nodes), 1.0))
    assert float(end[:, GROUNDWATER].max()) == 0.0
    (out["q_base"].sum() + out["etr"].sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="la compilation est éprouvée sur carte graphique, où elle sert")
def test_compiled_step_matches_eager():
    torch.manual_seed(0)
    days, nodes = 30, 16
    dev = torch.device("cuda")
    inputs = dict(precip=torch.rand(days, nodes, device=dev) * 20.0, temp=torch.randn(days, nodes, device=dev) * 8.0, etp=torch.rand(days, nodes, device=dev) * 4.0, pumping=torch.rand(days, nodes, device=dev) * 0.5)
    forcing = torch.randn(days, nodes, CONFIG.n_forcing, device=dev)
    static = torch.randn(nodes, CONFIG.n_static, device=dev)
    results = []
    for compiled in (False, True):
        torch.manual_seed(1)
        model = GatedStores(dataclasses.replace(CONFIG, compile_step=compiled)).to(dev)
        laws = model.static_laws(static)
        gates = model.gate_terms(forcing, laws.latent)
        out, end = model.run(model.initial_state(nodes, device=dev), inputs["precip"], inputs["temp"], inputs["etp"], gates, laws, inputs["pumping"])
        (out["q_fast"].sum() + out["q_base"].sum() + out["etr"].sum() + end.sum()).backward()
        results.append((torch.cat([out[k].flatten() for k in out]).detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
    for a, b in zip(results[0], results[1]):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)


def test_split_reading_hillslope_closes_balance_and_rises_with_fill(case):
    _, precip, temp, etp, gates, _ = case
    torch.manual_seed(5)
    model = GatedStores(dataclasses.replace(CONFIG, split_reads_hillslope=True)).double()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    static = torch.randn(NODES, CONFIG.n_static)
    with torch.no_grad():
        laws = model.static_laws(static)
        out, end = model.run(model.initial_state(NODES, dtype=precip.dtype), precip, temp, etp, gates, laws, torch.zeros_like(precip), keep_states=True)
    left = out["q_fast"] + out["q_interflow"] + out["q_base"] + out["etr"] + out["pumping_taken"]
    residual = precip.sum(0) - left.sum(0) - end.sum(-1)
    assert float(residual.abs().max()) < 1e-8 * float(precip.sum(0).max())
    # la porte de partage croît avec le remplissage du versant : à terme récurrent égal, un versant plus plein envoie une plus grande part en écoulement hypodermique
    fill = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
    h = (laws.weight[:, 4, None, :] * torch.sigmoid(laws.slope[:, 4, None, :] * (fill[None, :, None] - laws.knot[:, 4, None, :]))).sum(-1)
    assert bool((h.diff(dim=-1) >= 0.0).all())


def test_gru_reading_stores_closes_balance_and_reads_the_stores():
    """GRU qui avance dans la boucle des stocks : bilan fermé sur 25 ans, état caché rendu avec les stocks, et des portes qui changent quand seul le stock de départ change."""
    torch.manual_seed(5)
    config = dataclasses.replace(CONFIG, gru_reads_stores=True)
    model = GatedStores(config).double()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    days = 3 * 365
    day = torch.arange(days, dtype=torch.float64)[:, None]
    season = torch.cos(2.0 * math.pi * (day - 200.0) / 365.0)
    temp = 5.0 + 15.0 * season + torch.randn(days, NODES, dtype=torch.float64) * 4.0
    precip = torch.clamp(torch.randn(days, NODES, dtype=torch.float64) * 6.0 - 2.0, min=0.0)
    etp = torch.clamp(2.0 + 2.5 * season, min=0.0).expand(days, NODES).clone()
    forcing = torch.stack([precip / 5.0, temp / 10.0, etp / 3.0, season.expand(days, NODES)], dim=-1)
    with torch.no_grad():
        laws = model.static_laws(torch.randn(NODES, config.n_static, dtype=torch.float64))
        start = model.initial_state(NODES, dtype=torch.float64)
        assert start.shape == (NODES, 4 + config.hidden)
        pumping = torch.full_like(precip, 0.2)
        out, end = model.run(start, precip, temp, etp, None, laws, pumping, forcing=forcing)
        left = out["q_fast"] + out["q_interflow"] + out["q_base"] + out["etr"] + out["pumping_taken"]
        residual = precip.sum(0) - left.sum(0) - end[:, :4].sum(-1)
        assert float(residual.abs().max()) < 1e-8 * float(precip.sum(0).max())
        wet = start.clone()
        wet[:, 1] = 100.0  # zone racinaire pleine au départ, rien d'autre ne change
        out_wet, _ = model.run(wet, precip[:1], temp[:1], etp[:1], None, laws, pumping[:1], forcing=forcing[:1])
        out_dry, _ = model.run(start, precip[:1], temp[:1], etp[:1], None, laws, pumping[:1], forcing=forcing[:1])
        assert float((out_wet["snowfall"] - out_dry["snowfall"]).abs().max()) > 1e-6  # la part de neige ne lit aucun stock : seule la GRU la fait changer


def test_mass_cells_close_balance_and_bound_et():
    """Cellules de masse : bilan fermé sur trois ans, évapotranspiration jamais au-dessus de l'ETP, aucun stock négatif, et un pompage pris à la nappe."""
    torch.manual_seed(7)
    k = 5
    config = dataclasses.replace(CONFIG, gru_reads_stores=True, mass_cells=k, mass_output_bias=-1.0)
    model = GatedStores(config).double()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    days = 3 * 365
    day = torch.arange(days, dtype=torch.float64)[:, None]
    season = torch.cos(2.0 * math.pi * (day - 200.0) / 365.0)
    temp = 5.0 + 15.0 * season + torch.randn(days, NODES, dtype=torch.float64) * 4.0
    precip = torch.clamp(torch.randn(days, NODES, dtype=torch.float64) * 6.0 - 2.0, min=0.0)
    etp = torch.clamp(2.0 + 2.5 * season, min=0.0).expand(days, NODES).clone()
    forcing = torch.stack([precip / 5.0, temp / 10.0, etp / 3.0, season.expand(days, NODES)], dim=-1)
    with torch.no_grad():
        laws = model.static_laws(torch.randn(NODES, config.n_static, dtype=torch.float64))
        start = model.initial_state(NODES, dtype=torch.float64)
        assert start.shape == (NODES, 2 + k + config.hidden)
        pumping = torch.full_like(precip, 0.2)
        out, end = model.run(start, precip, temp, etp, None, laws, pumping, keep_states=True, forcing=forcing)
        left = out["q_fast"] + out["q_interflow"] + out["q_base"] + out["etr"] + out["pumping_taken"]
        residual = precip.sum(0) - left.sum(0) - end[:, :2 + k].sum(-1)
        assert float(residual.abs().max()) < 1e-8 * float(precip.sum(0).max())
        assert bool((out["etr"] <= etp + 1e-12).all())
        assert float(end[:, :2 + k].min()) >= -1e-12
        assert float(out["storage"].min()) >= -1e-12
        assert float(out["pumping_taken"].sum()) > 0.0


def test_mass_cells_blind_to_groundwater_isolate_pumping():
    """Cellules de masse dont la GRU ne lit pas la nappe : un pompage en nappe ne change ni l'écoulement rapide, ni l'ETR, ni la recharge ; seul le débit de base baisse."""
    torch.manual_seed(7)
    k = 5
    config = dataclasses.replace(CONFIG, gru_reads_stores=True, mass_cells=k, mass_output_bias=-1.0, gru_reads_groundwater=False)
    model = GatedStores(config).double()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    days = 2 * 365
    day = torch.arange(days, dtype=torch.float64)[:, None]
    season = torch.cos(2.0 * math.pi * (day - 200.0) / 365.0)
    temp = 5.0 + 15.0 * season + torch.randn(days, NODES, dtype=torch.float64) * 4.0
    precip = torch.clamp(torch.randn(days, NODES, dtype=torch.float64) * 6.0 - 2.0, min=0.0)
    etp = torch.clamp(2.0 + 2.5 * season, min=0.0).expand(days, NODES).clone()
    forcing = torch.stack([precip / 5.0, temp / 10.0, etp / 3.0, season.expand(days, NODES)], dim=-1)
    with torch.no_grad():
        laws = model.static_laws(torch.randn(NODES, config.n_static, dtype=torch.float64))
        start = model.initial_state(NODES, dtype=torch.float64)
        out_0, _ = model.run(start, precip, temp, etp, None, laws, torch.zeros_like(precip), forcing=forcing)
        out_p, _ = model.run(start, precip, temp, etp, None, laws, torch.full_like(precip, 0.2), forcing=forcing)
    for key in ("q_fast", "etr", "recharge"):
        assert float((out_0[key] - out_p[key]).abs().max()) < 1e-12
    assert float((out_0["q_base"] - out_p["q_base"]).sum()) > 0.0


def test_groundwater_et_gate_closes_balance_and_answers_dry_summer():
    """Porte de l'évaporation prise à la nappe : bilan fermé, ETR totale bornée par l'ETP, nappe jamais négative. Sans pluie et cellules vides, le débit de base ne dépend de l'ETP qu'avec la porte : sans elle, une nappe que rien n'évapore ne voit pas la sécheresse de l'été."""
    torch.manual_seed(7)
    k = 5
    days = 3 * 365
    day = torch.arange(days, dtype=torch.float64)[:, None]
    season = torch.cos(2.0 * math.pi * (day - 200.0) / 365.0)
    temp = 5.0 + 15.0 * season + torch.randn(days, NODES, dtype=torch.float64) * 4.0
    precip = torch.clamp(torch.randn(days, NODES, dtype=torch.float64) * 6.0 - 2.0, min=0.0)
    etp = torch.clamp(2.0 + 2.5 * season, min=0.0).expand(days, NODES).clone()
    forcing = torch.stack([precip / 5.0, temp / 10.0, etp / 3.0, season.expand(days, NODES)], dim=-1)
    base_flow = {}
    for gate in (False, True):
        torch.manual_seed(3)
        config = dataclasses.replace(CONFIG, gru_reads_stores=True, mass_cells=k, mass_output_bias=-1.0, groundwater_et_gate=gate, groundwater_et_bias=-1.0)
        model = GatedStores(config).double()
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.5)
        with torch.no_grad():
            laws = model.static_laws(torch.randn(NODES, config.n_static, dtype=torch.float64))
            start = model.initial_state(NODES, dtype=torch.float64)
            pumping = torch.full_like(precip, 0.2)
            out, end = model.run(start, precip, temp, etp, None, laws, pumping, keep_states=True, forcing=forcing)
            left = out["q_fast"] + out["q_interflow"] + out["q_base"] + out["etr"] + out["pumping_taken"]
            residual = precip.sum(0) - left.sum(0) - end[:, :2 + k].sum(-1)
            assert float(residual.abs().max()) < 1e-8 * float(precip.sum(0).max())
            assert bool((out["etr"] <= etp + 1e-12).all())
            assert float(out["storage"].min()) >= -1e-12
            assert ("etr_groundwater" in out) == gate
            if gate:
                assert float(out["etr_groundwater"].sum()) > 0.0
                assert bool((out["etr_groundwater"] <= out["etr"] + 1e-12).all())
            full = start.clone()
            full[:, 1] = 300.0  # nappe pleine, cellules vides, aucune pluie : aucune recharge
            dry = torch.zeros(90, NODES, dtype=torch.float64)
            warm = torch.full((90, NODES), 20.0, dtype=torch.float64)
            base_flow[gate] = [model.run(full, dry, warm, torch.full_like(dry, level), None, laws, torch.zeros_like(dry), forcing=forcing[:90])[0]["q_base"].sum(0) for level in (1.0, 5.0)]
    low, high = base_flow[False]
    assert float((low - high).abs().max()) < 1e-12
    low, high = base_flow[True]
    assert bool((high < low).all())


def test_extra_rate_range_starts_identical_and_widens_the_bound():
    """L'extension de la plage du taux de la nappe part d'une tête nulle : mêmes taux au départ, gradient non nul sur la tête, et la borne passe de log 30 à log 30 + l'extension."""
    torch.manual_seed(5)
    base = GatedStores(CONFIG)
    wide = GatedStores(dataclasses.replace(CONFIG, groundwater_rate_extra_log_range=2.0))
    missing = wide.load_state_dict(base.state_dict(), strict=False).missing_keys
    assert set(missing) == {"rate_extra_head.weight", "rate_extra_head.bias"}
    static = torch.randn(NODES, CONFIG.n_static)
    assert torch.equal(base.static_laws(static).groundwater_rate, wide.static_laws(static).groundwater_rate)
    wide.static_laws(static).groundwater_rate.log().sum().backward()
    assert wide.rate_extra_head.weight.grad.abs().sum() > 0
    with torch.no_grad():
        wide.rate_extra_head.bias.fill_(50.0)
        wide.static_head.bias[2] = 50.0
        rate_ref = CONFIG.groundwater_baseflow_ref_mm_day / CONFIG.groundwater_storage_ref_mm ** CONFIG.groundwater_exponent
        top = wide.static_laws(static).groundwater_rate / (rate_ref * torch.exp(wide.log_groundwater_rate))
    assert torch.allclose(top.log(), torch.full((NODES,), math.log(30.0) + 2.0), atol=1e-4)
