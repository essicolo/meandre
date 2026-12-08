"""Bancs de la colonne de sol à nappe déduite du profil (`meandre/vertical/hillslope_column.py`) : bilan d'eau, bornes physiques, continuité entre blocs, décrue sans pluie, convergence en sous-pas, gradients."""
import dataclasses
import math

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


# Loam de surface sur till non compacté (banque de matériaux d'Essi, Geo-slope 2003) ; conductivités en m/j.
TILL = dict(thetas=0.3168, theta_r=0.0, alpha=0.1416, n=2.0898, ks_vertical=0.432)
LOAM = dict(root_thetas=0.43, root_theta_r=0.078, root_alpha=3.6, root_n=1.56, root_ks_vertical=0.25)


def test_root_material_equal_to_profile_changes_nothing():
    rain, etp = forcing(365, 3, seed=4)
    same = {f"root_{k}": VALUES[k] for k in ("thetas", "theta_r", "alpha", "n", "ks_vertical")}
    one, s1 = build()
    two, s2 = build(**same)
    _, o1 = one.run(s1, rain, etp)
    _, o2 = two.run(s2, rain, etp)
    for k in o1:
        assert torch.equal(o1[k], o2[k]), k


def test_surface_soil_on_till_closes_balance_and_bounds():
    for config in (HillslopeConfig(), KISCH):
        # `build` prend `n` pour le nombre de tronçons : les paramètres passent donc directement.
        column = HillslopeColumn(uniform_params(3, (0.25, 0.75), **{**VALUES, **TILL, **LOAM, "rock_thickness_m": 30.0, "rock_porosity": 0.01, "rock_ks": 0.05}), config)
        state = column.initial_state(torch.full((3, 2), 1.5, dtype=torch.float64))
        rain, etp = forcing(730, 3, seed=5)
        start = column.total_water(state)
        for t in range(rain.shape[0]):
            before = column.total_water(state)
            state, out = column.step(state, rain[t], etp[t])
            assert (out["etr"] <= etp[t] + 1e-9).all()
            assert (state.root_water >= column.root_residual - 1e-9).all() and (state.root_water <= column.root_saturated + 1e-9).all()
            error = rain[t] - out["q_surface"] - out["q_base"] - out["etr"] - (column.total_water(state) - before)
            assert error.abs().max() < 1e-6 * max(float(rain[t].max()), 1.0)


def test_boussinesq_aquifer_recession_exponent():
    """Zone saturée de Boussinesq sur un versant horizontal drainé par une rivière au niveau de sa base, vidange sans pluie ni évaporation : en régime établi, -dQ/dt croît comme Q^1,5 (Brutsaert et Nieber 1977), et le bilan ferme. Porosité et conductivité tirées des récessions et des couples puits-station (0,01 ; 3,6e-4 m/s). La conductivité verticale est nulle en pratique, pour que la zone racinaire ne nourrisse pas la nappe."""
    params = uniform_params(1, (0.125,) * 8, **{**VALUES, "drainable_porosity": 0.01, "ks_lateral": 3.6e-4 * 86400.0, "profile_depth_m": 3.0, "channel_depth_m": 3.0, "decay_length_m": None, "slope": 0.0, "ks_vertical": 1e-9})
    column = HillslopeColumn(params)
    state = column.initial_state(torch.full((1, 8), 1.0, dtype=torch.float64))
    zero = torch.zeros(400, 1, dtype=torch.float64)
    start = column.total_water(state)
    end, out = column.run(state, zero, zero)
    q = out["q_base"][:, 0]
    assert abs(float(start - column.total_water(end) - q.sum())) < 1e-9 * float(q.sum())
    dq = -(q[2:] - q[:-2])[150:390] / 2.0
    x, y = torch.log(q[1:-1][150:390]), torch.log(dq)
    b = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    assert 1.45 < b < 1.52, b


def _aquifer_recession(**extra):
    """Vidange sans pluie ni évaporation de la zone saturée de Boussinesq du banc de Brutsaert et Nieber, avec ou sans conductivité décroissante ; rend le débit, l'eau de départ et l'eau de fin."""
    params = uniform_params(1, (0.125,) * 8, **{**VALUES, "drainable_porosity": 0.01, "ks_lateral": 3.6e-5 * 86400.0, "profile_depth_m": 3.0, "channel_depth_m": 3.0, "decay_length_m": None, "slope": 0.0, "ks_vertical": 1e-9, **extra})
    column = HillslopeColumn(params)
    state = column.initial_state(torch.full((1, 8), 0.8, dtype=torch.float64))
    zero = torch.zeros(300, 1, dtype=torch.float64)
    end, out = column.run(state, zero, zero)
    return out["q_base"][:, 0], column.total_water(state), column.total_water(end)


def test_shallow_conductivity_zero_is_uniform_aquifer():
    """Une conductivité supplémentaire nulle redonne l'aquifère uniforme : la méthode de Newton part de la racine exacte du trinôme et n'en bouge pas."""
    q0, _, _ = _aquifer_recession()
    q1, _, _ = _aquifer_recession(ks_shallow=0.0, shallow_decay_m=0.5)
    assert float((q0 - q1).abs().max()) < 1e-12 * float(q0.max())


def test_shallow_conductivity_alone_gives_exponential_recession():
    """Conductivité purement exponentielle avec la profondeur (TOPMODEL, Beven et Kirkby 1979) : la transmissivité croît comme exp(h / m), le débit comme exponentielle du stock, et -dQ/dt croît comme Q^2 au lieu de Q^1,5 pour l'aquifère uniforme. Le bilan ferme."""
    params = uniform_params(1, (0.125,) * 8, **{**VALUES, "drainable_porosity": 0.01, "ks_lateral": 1e-9, "ks_shallow": 3.6e-4 * 86400.0, "shallow_decay_m": 0.2, "profile_depth_m": 3.0, "channel_depth_m": 3.0, "decay_length_m": None, "slope": 0.0, "ks_vertical": 1e-9})
    column = HillslopeColumn(params)
    state = column.initial_state(torch.full((1, 8), 0.6, dtype=torch.float64))
    zero = torch.zeros(400, 1, dtype=torch.float64)
    start = column.total_water(state)
    end, out = column.run(state, zero, zero)
    q = out["q_base"][:, 0]
    assert abs(float(start - column.total_water(end) - q.sum())) < 1e-9 * float(q.sum())
    dq = -(q[2:] - q[:-2])[120:390] / 2.0
    x, y = torch.log(q[1:-1][120:390]), torch.log(dq)
    b = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    assert 1.85 < b < 2.15, b


def _convergent(width):
    """Versant de Boussinesq en pente sous pluie constante puis sans pluie, avec ou sans largeur variable ; rend la colonne, l'état de départ, l'état de fin et les flux."""
    params = uniform_params(1, (0.125,) * 8, **{**VALUES, "drainable_porosity": 0.03, "ks_lateral": 4e-6 * 86400.0, "profile_depth_m": 4.0, "channel_depth_m": 1.0, "decay_length_m": None, "slope": 0.05})
    if width is not None:
        params.width = torch.tensor([width], dtype=torch.float64)
    column = HillslopeColumn(params)
    state = column.initial_state(torch.full((1, 8), 1.5, dtype=torch.float64))
    rain = torch.cat([torch.full((120, 1), 4.0, dtype=torch.float64), torch.zeros(120, 1, dtype=torch.float64)])
    end, out = column.run(state, rain, torch.zeros_like(rain), keep_depth=True)
    return column, state, end, out


def test_uniform_width_is_the_planar_hillslope():
    """Des largeurs toutes égales redonnent le versant plan."""
    _, _, end0, out0 = _convergent(None)
    _, _, end1, out1 = _convergent([2.0] * 8)
    assert float((out0["q_base"] - out1["q_base"]).abs().max()) < 1e-9 * float(out0["q_base"].max())


def test_convergent_hillslope_raises_the_near_stream_water_table_and_closes_balance():
    """Largeur qui se rétrécit vers la rivière (largeur proportionnelle à l'aire amont divisée par exp(TWI), TWI croissant vers la rivière) : la nappe de la position de la rivière est plus haute que sur le versant plan, et le bilan ferme."""
    width = [(8 - k) / 8.0 * math.exp(-(12.0 - k)) for k in range(8)]
    column, start, end, out = _convergent(width)
    _, _, _, flat = _convergent(None)
    total_in = 120 * 4.0
    out_sum = float((out["q_base"] + out["q_surface"] + out["etr"]).sum())
    assert abs(float(column.total_water(end) - column.total_water(start)) - (total_in - out_sum)) < 1e-6 * total_in
    assert float(out["water_table_depth"][:120, 0, 0].mean()) < float(flat["water_table_depth"][:120, 0, 0].mean())


def _storm_peak(n_pos, scheme):
    """Versant de Boussinesq en pente, recharge posée dans la zone saturée (20 jours à 4 mm/j, orage de 30 mm au jour 40), pas d'un jour : rend la pointe du débit souterrain après l'orage et l'écart de bilan."""
    params = uniform_params(1, (1.0 / n_pos,) * n_pos, length_m=240.0, slope=0.05, root_depth_m=0.5, profile_depth_m=6.0, thetas=0.4, theta_r=0.05, alpha=1.0, n=1.5, ks_vertical=0.35, ks_lateral=4e-6 * 86400.0, drainable_porosity=0.03, channel_depth_m=0.9)
    column = HillslopeColumn(params, HillslopeConfig(lateral_scheme=scheme))
    profile = column.initial_state(torch.full((1, n_pos), 3.0, dtype=torch.float64)).profile_water
    start = float((profile * params.fraction).sum())
    rain = [4.0] * 20 + [0.0] * 20 + [30.0] + [0.0] * 9
    q, gone = [], 0.0
    for r in rain:
        profile, out = column._aquifer_implicit_step(profile + r, 1.0) if scheme == "implicit" else column._aquifer_lateral_step(profile + r, 1.0)
        excess = torch.clamp(profile - column.profile_saturated, min=0.0)
        profile = profile - excess
        gone += float((excess * params.fraction).sum()) + float(out[0])
        q.append(float(out[0]))
    balance = start + sum(rain) - gone - float((profile * params.fraction).sum())
    return max(q[40:]), balance


def test_implicit_aquifer_step_converges_with_positions_at_daily_step():
    """Au pas d'un jour, le balayage de la crête à la rivière, charge aval prise au début du pas, fait croître la pointe d'orage sans borne avec le nombre de positions (banc du 2026-12-08, contre une référence de Boussinesq sur 240 mailles : 0,60, 0,98, 1,63, 2,44 pour 2, 8, 32, 64 positions) ; le pas implicite couplé converge, et son bilan ferme."""
    p16, b16 = _storm_peak(16, "implicit")
    p32, b32 = _storm_peak(32, "implicit")
    p64, b64 = _storm_peak(64, "implicit")
    assert abs(p64 / p32 - 1.0) < abs(p32 / p16 - 1.0) < 0.5, (p16, p32, p64)
    assert abs(p64 / p32 - 1.0) < 0.15, (p32, p64)
    assert max(abs(b16), abs(b32), abs(b64)) < 1e-8
    s32, _ = _storm_peak(32, "sweep")
    s64, _ = _storm_peak(64, "sweep")
    assert s64 / s32 > 1.3, (s32, s64)  # l'ancien schéma diverge


def test_implicit_aquifer_step_gradients_are_finite():
    """Gradient du pas implicite par la dernière itération de Newton à jacobien figé : fini, et du signe attendu (plus de conductivité, plus de débit en décrue)."""
    k = torch.tensor(4e-6 * 86400.0, dtype=torch.float64, requires_grad=True)
    params = uniform_params(1, (0.25,) * 4, length_m=240.0, slope=0.05, root_depth_m=0.5, profile_depth_m=6.0, thetas=0.4, theta_r=0.05, alpha=1.0, n=1.5, ks_vertical=0.35, ks_lateral=1.0, drainable_porosity=0.03, channel_depth_m=0.9)
    params.ks_lateral = k * torch.ones_like(params.fraction)
    column = HillslopeColumn(params, HillslopeConfig(lateral_scheme="implicit"))
    profile = column.initial_state(torch.full((1, 4), 2.0, dtype=torch.float64)).profile_water.detach()
    total = 0.0
    for _ in range(10):
        profile, q = column._aquifer_implicit_step(profile, 1.0)
        total = total + q.sum()
    total.backward()
    assert torch.isfinite(k.grad) and float(k.grad) > 0.0


def surface_build(n=3, depth=0.05, exponent=8.0, water_table=1.5, **changes):
    params = uniform_params(n, (0.25, 0.75), **{**VALUES, **changes})
    params.surface_depth_m = torch.full_like(params.fraction, depth)
    column = HillslopeColumn(params, HillslopeConfig(surface_runoff_exponent=exponent))
    return column, column.initial_state(torch.full_like(params.fraction, water_table))


def test_surface_horizon_closes_balance_and_bounds():
    column, state = surface_build()
    rain, etp = forcing(1095, 3, seed=4)
    start = column.total_water(state)
    s = state
    for t in range(rain.shape[0]):
        s, out = column.step(s, rain[t], etp[t])
        assert (out["etr"] <= etp[t] + 1e-9).all()
        assert (s.surface_water >= column.surface_residual - 1e-9).all() and (s.surface_water <= column.surface_saturated + 1e-9).all()
    end, out = column.run(state, rain, etp)
    leaving = out["q_surface"] + out["q_base"] + out["etr"]
    error = rain.sum(0) - leaving.sum(0) - (column.total_water(end) - start)
    assert error.abs().max() < 1e-6 * rain.sum(0).max()


def test_surface_horizon_runoff_share_grows_with_storm_size():
    """Sur un horizon de surface sec, nappe profonde (part saturée négligeable), la part ruisselée d'un orage de 60 mm dépasse de loin celle d'un orage de 10 mm ; sans horizon, les deux parts sont égales (aire saturée seule)."""
    shares = {}
    for depth in (0.05, None):
        for storm in (10.0, 60.0):
            if depth is None:
                column, state = build(n=1)
                state = column.initial_state(torch.full_like(column.p.fraction, 2.5))
            else:
                column, state = surface_build(n=1, depth=depth, water_table=2.5)
            _, out = column.step(state, torch.tensor([storm], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64))
            shares[(depth, storm)] = float(out["q_surface"][0]) / storm
    assert shares[(0.05, 60.0)] > 3.0 * shares[(0.05, 10.0)]
    assert abs(shares[(None, 60.0)] - shares[(None, 10.0)]) < 1e-6
