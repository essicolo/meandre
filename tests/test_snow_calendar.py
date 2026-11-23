"""Banc de la sonde du calendrier de fonte (`probe.snow_calendar`, `meandre/probes/snow_calendar.py`), écrit le 2026-11-23.

Le débit n'identifie pas la carte de fonte : la sonde cale le module de neige seul contre une grille de neige de référence, sur le calendrier et non sur la quantité. Le banc vérifie trois choses : le calendrier se lit sans dépendre du niveau du manteau ; les hivers incomplets sont écartés ; avec une référence fabriquée par le module de neige lui-même, à paramètres connus et à niveau faussé de 30 %, la grille retrouve ces paramètres sur chaque tronçon.
"""
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from meandre.hydrotel.snow import DegreJourModifie, init_ce
from meandre.probes import snow_calendar as sc
from meandre.utils.settings import SCHEMA


def triangle(shift: int = 0, level: float = 1.0) -> torch.Tensor:
    """Manteau qui monte de 1 mm par jour pendant 100 jours puis fond de 2,5 mm par jour."""
    t = torch.arange(200, dtype=torch.float32) - shift
    swe = torch.where(t <= 100, t.clamp(min=0.0), (100.0 - 2.5 * (t - 100.0)).clamp(min=0.0))
    return (level * swe)[:, None]


def test_calendar_is_read_from_the_snowpack_shape():
    peak, days = sc.depletion_days(triangle(), (0.75, 0.5, 0.1), 30.0)
    assert float(peak) == 100.0
    assert days[:, 0].tolist() == [111.0, 121.0, 137.0]


def test_calendar_ignores_the_amount_of_snow():
    """Un manteau plus épais de 35 % à calendrier égal rend les mêmes dates : c'est ce qui sépare la sonde d'une comparaison en millimètres."""
    assert torch.equal(sc.depletion_days(triangle(level=1.35), (0.75, 0.5, 0.1), 30.0)[1], sc.depletion_days(triangle(), (0.75, 0.5, 0.1), 30.0)[1])


def test_calendar_follows_a_shift_in_days():
    late = sc.depletion_days(triangle(shift=3), (0.75, 0.5, 0.1), 30.0)[1]
    assert (late - sc.depletion_days(triangle(), (0.75, 0.5, 0.1), 30.0)[1])[:, 0].tolist() == [3.0, 3.0, 3.0]


def test_winters_without_snow_or_with_gaps_are_left_out():
    thin = sc.depletion_days(triangle(level=0.2), (0.5,), 30.0)[1]
    gap = triangle()
    gap[50, 0] = float("nan")
    assert torch.isnan(thin).all() and torch.isnan(sc.depletion_days(gap, (0.5,), 30.0)[1]).all()


def test_only_complete_winters_are_kept():
    dates = pd.date_range("2000-01-01", "2003-06-30", freq="D")
    assert list(sc.winter_windows(dates, 2000, 2003)) == [2001, 2002]


N_NODES = 4
DATES = pd.date_range("2000-09-01", "2004-08-31", freq="D")


def synthetic_setup():
    """Quatre tronçons de climat de plus en plus froid, quatre hivers ; partition pluie-neige à 0 degré."""
    doy = torch.tensor(DATES.dayofyear.to_numpy(), dtype=torch.float64)
    cold = torch.tensor([0.0, -2.0, 1.0, -4.0], dtype=torch.float64)
    mean = 4.0 + 15.0 * torch.sin(2.0 * math.pi * (doy - 110.0) / 365.0)
    forcing = torch.zeros((len(DATES), N_NODES, 6), dtype=torch.float64)
    forcing[:, :, 0] = torch.where(torch.arange(len(DATES)) % 2 == 0, 6.0, 0.0)[:, None]
    forcing[:, :, 1] = mean[:, None] + cold[None, :] - 5.0
    forcing[:, :, 2] = mean[:, None] + cold[None, :] + 5.0
    forcing[:, :, 5] = 0.5
    full = lambda v: torch.full((N_NODES,), float(v), dtype=torch.float64)
    ce1, ce0 = init_ce(full(47.0), full(0.05), full(0.0))
    p_snow = dict(lat=full(47.0), ce1=ce1, ce0=ce0, pct_conifers=full(0.5), pct_feuillus=full(0.3), pct_autres=full(0.2), coeff_fonte_conifers=full(0.012), coeff_fonte_feuillus=full(0.014), coeff_fonte_decouver=full(0.016), seuil_fonte_conifers=full(0.0), seuil_fonte_feuillus=full(0.0), seuil_fonte_decouver=full(0.0), taux_fonte_geo=full(0.5), densite_max=full(466.0), constante_tassement=full(0.1))

    def split(precipitation, tmin, tmax, ea=None):
        rain_share = torch.clamp(tmax / (tmax - tmin), 0.0, 1.0)
        return precipitation * rain_share, precipitation * (1.0 - rain_share)

    column = SimpleNamespace(snow=DegreJourModifie(pas_de_temps=24), _split_precip=split, sw_channel=None, sublimation_mode=None, _static={"snow": p_snow}, params_from_nerf=lambda *args: None)
    return column, forcing, doy, p_snow


def test_grid_recovers_melt_parameters_hidden_in_a_reference_of_wrong_level(tmp_path):
    """Jumeau : la référence sort du module de neige avec un facteur de fonte x 0,8 et un seuil relevé de 0,5 degré, puis son niveau est réduit de 30 %. La grille doit choisir cette variante sur chaque tronçon, et son calendrier doit tenir sur l'hiver de vérification."""
    column, forcing, doy, p_snow = synthetic_setup()
    truth = sc.snow_only(column, forcing, doy, sc.variant_parameters(p_snow, 0.8, 0.5))
    assert float(truth.max()) > 100.0
    spec = tmp_path / "calendrier.toml"
    output = tmp_path / "calendrier.npz"
    spec.write_text(f'output = "{output.as_posix()}"\nmultipliers = [0.6, 0.8, 1.0, 1.2]\noffsets = [-0.5, 0.0, 0.5]\nfit_winters = [2001, 2003]\ncheck_winters = [2004, 2004]\n', encoding="utf-8")
    model = SimpleNamespace(vertical_column=column, spatial_encoder=lambda coords, territorial: None)
    territorial = SimpleNamespace(to_tensor=lambda: None)
    sc.run_snow_calendar(model, forcing, doy, DATES, torch.zeros((N_NODES, 2), dtype=torch.float64), territorial, (0.7 * truth).numpy(), str(spec), station_idx=[0, 3])
    z = np.load(output)
    chosen = [(float(z["multipliers"][i]), float(z["offsets"][i])) for i in z["best"]]
    assert chosen == [(0.8, 0.5)] * N_NODES
    assert bool(z["usable"].all())
    assert float(z["cost_check"][z["best"], np.arange(N_NODES)].max()) == 0.0
    neutral = list(zip(z["multipliers"], z["offsets"])).index((1.0, 0.0))
    assert float(np.abs(z["bias_fit"][neutral]).max()) >= 1.0
    assert z["swe_stations_neutral"].shape == (len(DATES), 2)


def test_absolute_grid_does_not_depend_on_the_learned_melt_map(tmp_path):
    """Mode absolu : deux colonnes dont les cartes de fonte apprises diffèrent d'un facteur deux rendent le même calage, celui de la référence (échelle 0,8, seuil 0,5 degré)."""
    chosen = []
    for learned in (1.0, 2.0):
        column, forcing, doy, p_snow = synthetic_setup()
        raw = lambda mm: torch.tensor(math.log(math.exp(mm) - 1.0), dtype=torch.float64)
        column.sp_fonte_conif, column.sp_fonte_feu, column.sp_fonte_dec = raw(12.0), raw(14.0), raw(16.0)
        truth = sc.snow_only(column, forcing, doy, sc.variant_parameters(p_snow, 0.8, 0.5))
        column._static = {"snow": sc.variant_parameters(p_snow, learned, 0.0)}
        spec = tmp_path / f"absolu-{learned}.toml"
        output = tmp_path / f"absolu-{learned}.npz"
        spec.write_text(f'output = "{output.as_posix()}"\nabsolute = true\nmultipliers = [0.6, 0.8, 1.0]\noffsets = [0.0, 0.5]\nfit_winters = [2001, 2003]\ncheck_winters = [2004, 2004]\n', encoding="utf-8")
        model = SimpleNamespace(vertical_column=column, spatial_encoder=lambda coords, territorial: None)
        sc.run_snow_calendar(model, forcing, doy, DATES, torch.zeros((N_NODES, 2), dtype=torch.float64), SimpleNamespace(to_tensor=lambda: None), (0.7 * truth).numpy(), str(spec))
        z = np.load(output)
        chosen.append([(float(z["multipliers"][i]), float(z["offsets"][i])) for i in z["best"]])
    assert chosen[0] == chosen[1] == [(0.8, 0.5)] * N_NODES


def test_flat_reach_gives_the_same_snowpack_with_or_without_bands():
    """Des tranches toutes à l'altitude moyenne redonnent le manteau du tronçon traité comme un point."""
    column, forcing, doy, p_snow = synthetic_setup()
    point = sc.snow_only(column, forcing, doy, p_snow)
    banded = sc.banded_snow(column, forcing, doy, p_snow, torch.zeros((3, N_NODES), dtype=torch.float64), -6.5)
    assert torch.allclose(point, banded, atol=1e-4)


def test_elevation_bands_stretch_the_melt():
    """Trois tranches à 300 m d'écart, gradient de −6,5 degrés par kilomètre : la tranche haute fond plus tard, la basse plus tôt, et le manteau du tronçon met plus de jours à passer de 75 % à 10 % de son maximum ; sa mi-fonte bouge de moins de jours que sa durée ne s'allonge."""
    column, forcing, doy, p_snow = synthetic_setup()
    relief = torch.tensor([-300.0, 0.0, 300.0], dtype=torch.float64)[:, None].expand(3, N_NODES)
    point = sc.snow_only(column, forcing, doy, p_snow)
    banded = sc.banded_snow(column, forcing, doy, p_snow, relief, -6.5)
    a, b = sc.winter_windows(DATES, 2002, 2002)[2002]
    days_point = sc.depletion_days(point[a:b], (0.75, 0.5, 0.1), 30.0)[1]
    days_banded = sc.depletion_days(banded[a:b], (0.75, 0.5, 0.1), 30.0)[1]
    longer = (days_banded[2] - days_banded[0]) - (days_point[2] - days_point[0])
    assert bool((longer >= 2.0).all()), longer
    assert bool(((days_banded[1] - days_point[1]).abs() < longer).all())


def test_sublimation_is_refused_rather_than_ignored():
    column, forcing, doy, p_snow = synthetic_setup()
    column.sublimation_mode = "kuzmin"
    with pytest.raises(NotImplementedError):
        sc.snow_only(column, forcing[:5], doy[:5], p_snow)


def test_setting_is_declared_as_a_launch_tool():
    assert "probe.snow_calendar" in SCHEMA and SCHEMA["probe.snow_calendar"].default is None
