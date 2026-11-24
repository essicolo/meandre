"""Banc du calendrier de fonte jugé contre les relevés de neige au sol (`ground_sites` de la sonde du calendrier), écrit le 2026-11-24.

Motif (R656) : en Gaspésie, NEISIM fond plus vite que le réseau de mesure au sol ; une carte de fonte calée sur NEISIM y hérite d'un calendrier trop hâtif. La sonde juge donc aussi chaque variante contre les relevés : part du manteau de mars encore présente aux relevés suivants, simulée moins mesurée.
"""
import numpy as np
import pandas as pd
import torch

from meandre.probes.snow_calendar import ground_calendar_errors, prepare_ground_sites

DATES = pd.date_range("2010-01-01", "2011-06-30")


def survey(site: str, node: int, values: dict) -> pd.DataFrame:
    return pd.DataFrame([{"site": site, "node": node, "date": d, "swe_mm": v} for d, v in values.items()])


def melting_series(start: str, days_to_melt: int, peak: float = 200.0) -> np.ndarray:
    """Manteau qui vaut `peak` jusqu'à `start`, puis décroît linéairement à zéro en `days_to_melt` jours."""
    t = np.arange(len(DATES))
    i0 = DATES.get_loc(pd.Timestamp(start))
    return np.clip(peak * (1.0 - (t - i0) / days_to_melt), 0.0, peak).astype(np.float32)


def test_identical_calendar_gives_no_error():
    swe = torch.from_numpy(np.stack([melting_series("2011-03-20", 40)], axis=1))
    obs = {d: float(swe[DATES.get_loc(pd.Timestamp(d)), 0]) for d in ("2011-03-05", "2011-04-01", "2011-04-15", "2011-05-01")}
    prepared = prepare_ground_sites(survey("A", 0, obs), DATES)
    out = ground_calendar_errors(swe, prepared, [2011])
    assert len(prepared) == 3
    assert abs(float(out["bias"].iloc[0])) < 1e-6 and float(out["cost"].iloc[0]) < 1e-6


def test_earlier_melt_gives_a_negative_bias_whatever_the_quantity():
    """Le manteau simulé fond dix jours plus tôt et vaut le double : l'écart est négatif et ne dépend pas de la quantité."""
    observed = melting_series("2011-03-25", 40, peak=150.0)
    early = melting_series("2011-03-15", 40, peak=300.0)
    obs = {d: float(observed[DATES.get_loc(pd.Timestamp(d))]) for d in ("2011-03-05", "2011-04-01", "2011-04-15", "2011-05-01")}
    prepared = prepare_ground_sites(survey("A", 0, obs), DATES)
    out_early = ground_calendar_errors(torch.from_numpy(early[:, None]), prepared, [2011])
    out_same_twice = ground_calendar_errors(torch.from_numpy(2.0 * observed[:, None]), prepared, [2011])
    assert float(out_early["bias"].iloc[0]) < -0.1
    assert abs(float(out_same_twice["bias"].iloc[0])) < 1e-6


def test_winters_without_a_march_reference_are_skipped():
    obs = {"2011-04-01": 120.0, "2011-04-20": 60.0}
    assert prepare_ground_sites(survey("A", 0, obs), DATES).empty
    obs = {"2011-03-03": 10.0, "2011-04-01": 5.0}
    assert prepare_ground_sites(survey("A", 0, obs), DATES).empty


def test_sites_are_read_at_their_own_reach():
    a, b = melting_series("2011-03-20", 30), melting_series("2011-04-10", 30)
    swe = torch.from_numpy(np.stack([a, b], axis=1))
    obs_b = {d: float(b[DATES.get_loc(pd.Timestamp(d))]) for d in ("2011-03-05", "2011-04-15", "2011-05-01")}
    prepared = prepare_ground_sites(pd.concat([survey("B", 1, obs_b)]), DATES)
    out = ground_calendar_errors(swe, prepared, [2011])
    assert float(out["cost"].iloc[0]) < 1e-6
