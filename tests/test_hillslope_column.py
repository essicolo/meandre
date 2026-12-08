"""Bancs de la colonne de sol à nappe déduite du profil (`meandre/vertical/hillslope_column.py`) : bilan d'eau, bornes physiques, continuité entre blocs, décrue sans pluie, convergence en sous-pas, gradients."""
import dataclasses

import torch

from meandre.vertical.hillslope_column import HillslopeColumn, HillslopeConfig, uniform_params

# Valeurs d'un limon sur till, versant médian de la province (longueur de la densité de drainage, pente médiane).
VALUES = dict(length_m=273.0, slope=0.085, root_depth_m=0.5, profile_depth_m=3.0, thetas=0.45, theta_r=0.08, alpha=2.0, n=1.4, ks_vertical=0.25, ks_lateral=25.0, decay_length_m=1.0)


def forcing(days, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(days, dtype=torch.float64)
    wet = (torch.rand(days, n, generator=g, dtype=torch.float64) < 0.3).double()
    rain = wet * torch.distributions.Exponential(torch.tensor(0.1, dtype=torch.float64)).sample((days, n))
    etp = (2.0 + 2.0 * torch.sin(2 * torch.pi * (t - 100) / 365.0)).clamp(min=0.0)[:, None].expand(-1, n)
    return rain, etp


def build(n=3, config=HillslopeConfig(), **changes):
    params = uniform_params(n, (0.25, 0.75), **{**VALUES, **changes})
    column = HillslopeColumn(params, config)
    return column, column.initial_state(torch.full_like(params.fraction, 1.5))


def test_water_balance_closes():
    column, state = build()
    rain, etp = forcing(1095, 3)
    pumping = torch.full_like(rain, 0.1)
    start = column.total_water(state)
    end, out = column.run(state, rain, etp, pumping)
    leaving = out["q_surface"] + out["q_base"] + out["etr"] + out["pumping_taken"]
    error = rain.sum(0) - leaving.sum(0) - (column.total_water(end) - start)
    assert error.abs().max() < 1e-6 * rain.sum(0).max()


def test_physical_bounds():
    column, state = build()
    rain, etp = forcing(730, 3, seed=1)
    for t in range(rain.shape[0]):
        state, out = column.step(state, rain[t], etp[t])
        assert (out["etr"] <= etp[t] + 1e-9).all()
        assert (out["q_surface"] >= 0).all() and (out["q_base"] >= 0).all()
        assert (state.root_water >= column.root_residual - 1e-9).all() and (state.root_water <= column.root_saturated + 1e-9).all()
        assert (state.profile_water >= column.profile_dry - 1e-9).all() and (state.profile_water <= column.profile_saturated + 1e-9).all()


def test_two_blocks_equal_one():
    column, state = build()
    rain, etp = forcing(400, 3, seed=2)
    _, whole = column.run(state, rain, etp)
    middle, first = column.run(state, rain[:200], etp[:200])
    _, second = column.run(middle, rain[200:], etp[200:])
    for k in whole:
        assert torch.allclose(whole[k], torch.cat([first[k], second[k]]), atol=1e-12)


def test_dry_recession_is_monotone_and_near_stream_stays_wetter():
    column, _ = build(n=1)
    zero = torch.zeros(120, 1, dtype=torch.float64)
    state = column.initial_state(torch.full_like(column.p.fraction, 0.6))
    _, out = column.run(state, zero, zero, keep_depth=True)
    q = out["q_base"][:, 0]
    assert q[0] > 0 and (q[1:] <= q[:-1] + 1e-9).all()
    depth = out["water_table_depth"][:, 0]
    assert (depth[10:, 0] < depth[10:, 1]).all()


def test_daily_step_matches_fine_substeps_in_dry_recession():
    zero = torch.zeros(30, 1, dtype=torch.float64)
    series = []
    for sub in (1, 24):
        column, _ = build(n=1, config=dataclasses.replace(HillslopeConfig(), substeps=sub))
        state = column.initial_state(torch.full_like(column.p.fraction, 0.6))
        _, out = column.run(state, zero, zero)
        series.append(out["q_base"][:, 0])
    gap = (series[0] - series[1]).abs() / series[1]
    # Départ arbitraire hors équilibre : écart de 5,4 % au plus la première semaine (mesuré le 2026-12-07), sous 1 % une fois la décrue installée.
    assert gap[:7].max() < 0.06 and gap[10:].max() < 0.01


def test_one_step_per_day_close_to_substeps():
    rain, etp = forcing(730, 2, seed=3)
    totals = []
    for sub in (1, 8):
        column, state = build(n=2, config=dataclasses.replace(HillslopeConfig(), substeps=sub))
        _, out = column.run(state, rain, etp)
        totals.append(torch.stack([out["q_surface"].sum(0), out["q_base"].sum(0), out["etr"].sum(0)]))
    assert ((totals[0] - totals[1]).abs() / rain.sum(0)).max() < 0.05


def test_gradients_are_finite():
    params = uniform_params(2, (0.25, 0.75), **VALUES)
    for name in ("ks_lateral", "ks_vertical", "alpha", "n", "thetas"):
        getattr(params, name).requires_grad_(True)
    column = HillslopeColumn(params)
    state = column.initial_state(torch.full_like(params.fraction, 1.5))
    rain, etp = forcing(200, 2, seed=4)
    _, out = column.run(state, rain, etp)
    (out["q_base"].sum() + out["q_surface"].sum()).backward()
    for name in ("ks_lateral", "ks_vertical", "alpha", "n", "thetas"):
        g = getattr(params, name).grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


ROCK = dict(rock_thickness_m=30.0, rock_porosity=0.01, rock_ks=0.0864)


def test_rock_closes_balance_and_respects_bounds():
    column, state = build(**ROCK)
    rain, etp = forcing(1095, 3, seed=4)
    start = column.total_water(state)
    end, out = column.run(state, rain, etp, torch.full_like(rain, 0.1))
    leaving = out["q_surface"] + out["q_base"] + out["etr"] + out["pumping_taken"]
    error = rain.sum(0) - leaving.sum(0) - (column.total_water(end) - start)
    assert error.abs().max() < 1e-6 * rain.sum(0).max()
    assert (end.profile_water >= column.profile_dry - 1e-9).all() and (end.profile_water <= column.profile_saturated + 1e-9).all()


def test_rock_sustains_baseflow_after_the_deposit_drains():
    """Sol mince (1,5 m), quatre mois secs sous une ETP d'été de 3 mm/j : sans roc le débit de base s'arrête vers le troisième mois, avec un roc de 1e-6 m/s sur 30 m il dure."""
    summer = dict(profile_depth_m=1.5)
    zero = torch.zeros(240, 1, dtype=torch.float64)
    etp = torch.full_like(zero, 3.0)
    q = {}
    for name, extra in (("sans", {}), ("avec", ROCK)):
        column, _ = build(n=1, **summer, **extra)
        state = column.initial_state(torch.full_like(column.p.fraction, 0.6))
        _, out = column.run(state, zero, etp)
        q[name] = out["q_base"][:, 0]
    late = slice(100, 130)
    assert q["sans"][late].mean() < 0.01
    assert q["avec"][late].mean() > 0.05


def test_incised_channel_drains_a_flat_hillslope_below_the_bank():
    """Versant plat (pente 0,005) : nappe du bas de versant à 0,8 m, sous la berge à 0,17 m ; sans chenal elle ne s'écoule plus, un chenal de 1 m la draine."""
    zero = torch.zeros(60, 1, dtype=torch.float64)
    q = {}
    for name, extra in (("berge", {}), ("chenal", {"channel_depth_m": 1.0})):
        column, _ = build(n=1, slope=0.005, **extra)
        state = column.initial_state(torch.full_like(column.p.fraction, 0.8))
        _, out = column.run(state, zero, zero)
        q[name] = out["q_base"][:, 0]
    assert q["berge"][:5].sum() < 1e-9
    assert q["chenal"][:5].min() > 0.05


KISCH = dataclasses.replace(HillslopeConfig(), steady_flux_profile=True)


def test_kisch_zero_flux_table_is_hydrostatic():
    """Au flux nul, la table du profil de Kisch égale celle de l'équilibre hydrostatique. Avec roc, l'écart atteint 2,3 % aux points ajoutés dans le roc : la table hydrostatique y est interpolée linéairement entre les points de la grille d'origine, celle de Kisch calculée en chaque point (mesuré 2026-12-08)."""
    for rock, tolerance in (({}, 1e-3), (dict(rock_thickness_m=30.0, rock_porosity=0.01, rock_ks=0.05), 3e-2)):
        hydro, _ = build(**rock)
        kisch, _ = build(config=KISCH, **rock)
        rel = (kisch.profile_eq_flux[:, 0] - hydro.profile_eq).abs() / hydro.profile_eq.clamp(min=1.0)
        assert rel.max() < tolerance, rel.max()


def test_kisch_balance_closes_and_bounds_hold():
    column, state = build(config=KISCH, rock_thickness_m=30.0, rock_porosity=0.01, rock_ks=0.05)
    rain, etp = forcing(730, 3, seed=3)
    pumping = torch.full_like(rain, 0.1)
    start = column.total_water(state)
    end, out = column.run(state, rain, etp, pumping)
    leaving = out["q_surface"] + out["q_base"] + out["etr"] + out["pumping_taken"]
    error = rain.sum(0) - leaving.sum(0) - (column.total_water(end) - start)
    assert error.abs().max() < 1e-6 * rain.sum(0).max()
    assert (end.profile_flux >= 0).all() and torch.isfinite(end.profile_flux).all()


def test_kisch_flux_rises_with_recharge_then_decays():
    """Dix jours de pluie de 20 mm, puis deux cents jours secs : le flux du profil monte, puis décroît en plusieurs semaines, au rythme de l'onde cinématique dans la zone non saturée."""
    column, state = build(n=1, config=KISCH)
    rain = torch.zeros(210, 1, dtype=torch.float64)
    rain[:10] = 20.0
    etp = torch.zeros_like(rain)
    flux = []
    for t in range(210):
        state, _ = column.step(state, rain[t], etp[t])
        flux.append(state.profile_flux[0].clone())
    flux = torch.stack(flux)
    # Position du haut de versant, deux jours après la pluie : pendant la pluie, la nappe atteint les racines et le flux suit l'échange sans délai.
    after = flux[12:, 1]
    assert after[0] > 1.0
    assert (after[1:] <= after[:-1] + 1e-9).all()
    assert after[28] > 0.1 * after[0] and after[-1] < 0.1 * after[0]
