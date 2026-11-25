"""Banc du terme de fonte appris (`snow.learned_melt`), écrit le 2026-11-24.

Motif (R392) : la loi du degré-jour ne fond pas sous son seuil, alors que la fonte mesurée aux sites du réseau de neige au sol est fréquente sous un rayonnement fort par temps froid. Le terme appris ajoute une énergie de fonte monotone en température et en rayonnement, nulle au départ, qui passe par le bilan de chaleur du manteau.
"""
import torch

from meandre.hydrotel.snow import DegreJourModifie, init_state
from meandre.utils import settings
from meandre.vertical.learned_melt import LearnedMelt

N = 3


def snow_params(n=N):
    one = torch.ones(n, dtype=torch.float64)
    p = {"lat": 47.0 * one, "ce1": one, "ce0": 0.0 * one, "pct_conifers": 0.3 * one, "pct_feuillus": 0.3 * one, "pct_autres": 0.4 * one,
         "taux_fonte_geo": 0.0 * one, "densite_max": 450.0 * one, "constante_tassement": 0.1 * one}
    for c in DegreJourModifie.CLASSES:
        p["coeff_fonte_" + c] = 0.004 * one
        p["seuil_fonte_" + c] = 0.0 * one
    return p


def run(days, tmin, tmax, extra=None, snow_mm=200.0):
    snow = DegreJourModifie()
    p = snow_params()
    state = init_state(N)
    apport0, state = snow(torch.full((N,), -10.0, dtype=torch.float64), torch.full((N,), -5.0, dtype=torch.float64), torch.zeros(N, dtype=torch.float64), torch.full((N,), snow_mm, dtype=torch.float64), torch.tensor(60.0, dtype=torch.float64), state, p)
    total, stocks = 0.0, []
    for d in range(days):
        a, state = snow(torch.full((N,), tmin, dtype=torch.float64), torch.full((N,), tmax, dtype=torch.float64), torch.zeros(N, dtype=torch.float64), torch.zeros(N, dtype=torch.float64), torch.tensor(80.0 + d, dtype=torch.float64), state, p, extra_melt_m=extra)
        total += float(a.mean())
        stocks.append(float(state["couvert_nival_mm"].mean()))
    return total, stocks


def test_default_is_off():
    assert settings.get("snow.learned_melt") is False


def test_starts_at_zero():
    m = LearnedMelt().double()
    e = m(torch.full((N,), -5.0, dtype=torch.float64), torch.full((N,), 2.0, dtype=torch.float64), torch.full((N,), 15.0, dtype=torch.float64), torch.full((N,), 3.0, dtype=torch.float64), torch.full((N,), 0.5, dtype=torch.float64))
    assert float(e.detach().max()) < 1e-5


def test_every_weight_gets_a_gradient_above_adam_epsilon():
    """R659 : partie de 1e-8 m/j, l'énergie donnait des gradients sous l'epsilon d'Adam (1e-8) et le terme ne bougeait pas."""
    m = LearnedMelt().double()
    t = torch.linspace(-15.0, 10.0, 40, dtype=torch.float64)
    one = torch.ones_like(t)
    # Une perte de l'ordre d'une unité pour 1 mm/j d'énergie sur chaque nœud.
    (m(t - 4.0, t + 4.0, 10.0 * one, 3.0 * one, 0.5 * one).sum() * 1e3 / len(t)).backward()
    for name, p in m.named_parameters():
        assert float(p.grad.abs().max()) > 1e-6, name


def test_monotone_in_temperature_and_radiation():
    m = LearnedMelt().double()
    with torch.no_grad():
        m.amplitude.fill_(1.0)
    t = torch.linspace(-20.0, 15.0, 50, dtype=torch.float64)
    one = torch.ones_like(t)
    e_t = m(t - 4.0, t + 4.0, 8.0 * one, 3.0 * one, 0.5 * one)
    assert bool((torch.diff(e_t) >= 0).all())
    r = torch.linspace(0.0, 25.0, 50, dtype=torch.float64)
    e_r = m(-6.0 * one, -1.0 * one, r, 3.0 * one, 0.5 * one)
    assert bool((torch.diff(e_r) >= 0).all())
    assert bool((e_t >= 0).all()) and bool((e_r >= 0).all())


def test_cold_sunny_days_melt_only_with_the_learned_term():
    """Dix jours à −3 °C de moyenne (maximum +2 °C) : le degré-jour sur la moyenne ne fond rien. Une énergie de 10 mm/j doit d'abord combler le froid du manteau, que la convection avec l'air renouvelle chaque jour, puis elle fond ; 1 mm/j n'y suffit pas."""
    clone, _ = run(10, -8.0, 2.0)
    small, _ = run(10, -8.0, 2.0, extra=torch.full((N,), 0.001, dtype=torch.float64))
    large, _ = run(10, -8.0, 2.0, extra=torch.full((N,), 0.010, dtype=torch.float64))
    assert clone == 0.0
    assert small < large
    assert large > 5.0


def test_water_is_conserved():
    extra = torch.full((N,), 0.004, dtype=torch.float64)
    released, stocks = run(40, -2.0, 8.0, extra=extra)
    assert abs((200.0 - stocks[-1]) - released) < 0.5, (200.0 - stocks[-1], released)


def test_trainer_puts_the_term_in_the_learned_group():
    import inspect
    from meandre.training import trainer
    assert '"snow_learn_" in name' in inspect.getsource(trainer)
