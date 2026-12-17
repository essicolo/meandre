"""Bancs du gel du sol de l'audit du 1er décembre 2026, défaut n° 5 (R700).

Constat de l'audit : la porte de gel du sol à tranches se lit sur la profondeur du nœud gelé le plus profond, ferme l'infiltration et freine l'écoulement de tout le profil dès 15 cm de gel sans neige, et reste fermée des semaines après la neige, parce qu'un nœud à 60 cm reste gelé quand la surface a dégelé. Ces bancs posent trois références :

- la solution exacte de Neumann (Stefan à deux phases) pour la profondeur du front de gel d'un sol nu soumis à un échelon de température ; le schéma par conduction à diffusivité apparente la dépasse de 48 % à θ = 0,30, le même schéma avec chaleur latente explicite (`column.frost_latent_heat`) la suit à 3 % près ;
- le dégel par le haut : la part gelée de la couche 1 (`frozen_share`) s'annule quelques jours après la neige quand l'air est à +8 °C, même quand un nœud plus bas reste gelé ;
- l'infiltration en sol gelé : 20 cm de gel sans neige ne coupent plus l'écoulement latéral des tranches non gelées ni toute l'infiltration (`column.frozen_infiltration`).
"""
import math
from types import SimpleNamespace

import pytest
import torch
from scipy.optimize import brentq
from scipy.special import erf, erfc

from meandre.hydrotel import bv3c2 as bv
from meandre.hydrotel.frost import Rankinen, frozen_share, liquid_fraction, n_intervalles
from meandre.utils import settings
from meandre.vertical import soil_processes
from meandre.vertical.deep_slices import DeepSliceSoil
from meandre.vertical.hydrotel_column import HydrotelColumn

D = torch.float64
DZ = 0.05
DAY = 86400.0


def tensor(values):
    return torch.tensor(values, dtype=D)


@pytest.fixture
def frost_settings():
    keys = ("column.frost_scheme", "column.frost_latent_heat", "column.frost_latent_range_c", "column.frost_latent_iterations", "column.frozen_infiltration", "column.frozen_throttle", "column.interlayer_conductivity", "column.slices_saturation_scheme", "column.saturated_area_exponent")
    saved = {k: settings.get(k) for k in keys}
    yield
    for k, v in saved.items():
        settings.override(k, v, force=True)


def neumann_depth_m(t_surface, t_initial, t_front, conductivity, capacity, latent_j_per_m3, days):
    """Front de gel de la solution exacte de Neumann, mêmes conductivité et capacité dans les deux phases."""
    a = conductivity / capacity

    def balance(lam):
        frozen_side = conductivity * (t_front - t_surface) * math.exp(-lam ** 2) / (math.sqrt(math.pi * a) * erf(lam))
        thawed_side = conductivity * (t_initial - t_front) * math.exp(-lam ** 2) / (math.sqrt(math.pi * a) * erfc(lam))
        return frozen_side - thawed_side - lam * latent_j_per_m3 * math.sqrt(a)

    lam = brentq(balance, 1e-6, 5.0)
    return 2.0 * lam * math.sqrt(a * days * DAY)


def bare_soil_step(days, theta, latent, t_surface=-12.0, t_initial=4.0):
    """Sol nu à t_initial soumis à t_surface ; profondeurs de gel (cm) aux jours demandés. Diffusivité apparente 1,6e-7 m²/s, celle du C++ (0,8 / 5e6)."""
    settings.override("column.frost_scheme", "conduction", force=True)
    settings.override("column.frost_latent_heat", latent, force=True)
    frost = Rankinen()
    n_depth = n_intervalles(9.0, DZ)
    profile = torch.full((1, n_depth), t_initial, dtype=D)
    water = torch.full((1, n_depth), theta, dtype=D)
    one = torch.ones(1, dtype=D)
    depths = {}
    for d in range(1, max(days) + 1):
        profile, depth = frost(t_surface * one, t_surface * one, 0.0 * one, profile, one, one, one, alpha=1.6e-7 * one, fs=2.35 * one, water_content=water)
        if d in days:
            depths[d] = float(depth) / 100.0
    return depths


@pytest.mark.parametrize("theta", [0.15, 0.30])
def test_apparent_diffusivity_overshoots_neumann(frost_settings, theta):
    """Constat : chaleur latente répartie sur toutes les températures, le front d'un sol nu va trop loin (13 % à θ = 0,15, 48 % à 0,30 après 120 jours)."""
    settings.override("column.frost_latent_range_c", 1.0, force=True)
    reference = neumann_depth_m(-12.0, 4.0, -0.5, 0.8, 1.0e6, 3.34e8 * theta, 120)
    simulated = bare_soil_step((120,), theta, latent=False)[120]
    assert simulated > 1.10 * reference


@pytest.mark.parametrize("theta", [0.15, 0.30])
def test_latent_conduction_follows_neumann(frost_settings, theta):
    settings.override("column.frost_latent_range_c", 1.0, force=True)
    simulated = bare_soil_step((30, 60, 120), theta, latent=True)
    for days, depth in simulated.items():
        reference = neumann_depth_m(-12.0, 4.0, -0.5, 0.8, 1.0e6, 3.34e8 * theta, days)
        assert depth == pytest.approx(reference, rel=0.03)


def test_liquid_fraction_is_half_at_hydrotel_threshold():
    assert float(liquid_fraction(tensor([-0.5]), 1.0)) == pytest.approx(0.5)
    assert float(liquid_fraction(tensor([0.2]), 1.0)) == 1.0
    assert float(liquid_fraction(tensor([-3.0]), 1.0)) == 0.0


def test_frozen_share_integrates_the_profile():
    """Profil gelé (−5 °C) jusqu'à 20 cm, dégelé (+3 °C) dessous : part 1 pour la couche [0, 15 cm], 1/3 pour [15, 30 cm] au demi-pas près, 0 sous 30 cm."""
    n_depth = 41
    depth = torch.arange(n_depth, dtype=D) * DZ
    profile = torch.where(depth <= 0.2, torch.full_like(depth, -5.0), torch.full_like(depth, 3.0))[None, :]
    assert float(frozen_share(profile, DZ, tensor([0.0]), tensor([0.15]), 1.0)) == pytest.approx(1.0)
    # La cellule du nœud à 20 cm couvre [17,5 ; 22,5] cm : la part gelée de [15, 30] vaut 7,5 / 15.
    assert float(frozen_share(profile, DZ, tensor([0.15]), tensor([0.30]), 1.0)) == pytest.approx(0.5)
    shares = frozen_share(profile, DZ, tensor([[0.3, 1.0]]), tensor([[1.0, 20.0]]), 1.0)
    assert torch.allclose(shares, torch.zeros_like(shares))


def fabricated_winter(scheme, latent, snow_m):
    """Hiver fabriqué de l'audit : 30 jours à +2 °C, 120 jours à −12 °C sous une neige de hauteur constante, puis +8 °C sans neige."""
    settings.override("column.frost_scheme", scheme, force=True)
    settings.override("column.frost_latent_heat", latent, force=True)
    settings.override("column.frost_latent_range_c", 1.0, force=True)
    frost = Rankinen(0.05, 4.0, -0.5, 2.35, 0.8, 1.0e6, 4.0e6, pas_de_temps=24)
    n_depth = n_intervalles(9.0, DZ)
    profile = torch.full((1, n_depth), 4.0, dtype=D)
    water = torch.full((1, n_depth), 0.3, dtype=D)
    out = {}
    for d in range(1, 241):
        t_air, height = (2.0, 0.0) if d <= 30 else ((-12.0, snow_m) if d <= 150 else (8.0, 0.0))
        profile, depth = frost(tensor([t_air]), tensor([t_air]), tensor([height]), profile, 0.15, 0.7, 8.15, alpha=tensor([1.6e-7]), fs=tensor([2.35]), water_content=water)
        out[d - 150] = (float(depth), float(frozen_share(profile, DZ, tensor([0.0]), tensor([0.15]))))
    return out


def test_deepest_frozen_node_persists_after_snow(frost_settings):
    """Constat : avec le schéma relaxed de la recette, la profondeur du nœud gelé le plus profond vaut encore 88 cm trente jours après la neige (0,1 m de neige) ; la porte du clone, lue sur cette profondeur, reste fermée."""
    winter = fabricated_winter("relaxed", False, 0.10)
    assert winter[30][0] > 80.0


@pytest.mark.parametrize("snow_m", [0.10, 0.30, 0.60])
def test_layer1_thaws_from_the_top_within_days(frost_settings, snow_m):
    """La couche 1 dégèle par le haut en moins de cinq jours à +8 °C, quel que soit le gel restant plus bas ; le gel entier disparaît en moins de 60 jours."""
    winter = fabricated_winter("conduction", True, snow_m)
    assert winter[5][1] == 0.0
    assert winter[60][0] == 0.0


def slice_params(n_nodes, n_slices):
    """Loam de Carsel et Parrish (1988), profil de 9 m, couche 1 de 15 cm, versant de 241 m, pente de 5,6 %, lit à 0,8 m (cas médian de l'audit)."""
    thr, ths, al, nn, ks = 0.078, 0.43, 3.6, 1.56, 0.25
    p = bv.make_params("silt_loam", "silt_loam", "silt_loam", slope=0.05, fsa=1.0, fse=0.0, fsi=0.0)
    for k in list(p):
        if torch.is_tensor(p[k]):
            p[k] = p[k].to(D).reshape(-1)[:1].expand(n_nodes).clone()
    full = lambda v: torch.full((n_nodes,), v, dtype=D)
    p.update(z1=full(0.15), thetas1=full(ths), thetas3=full(ths), ks1=full(ks / 24), ks3=full(ks / 24), z2=full(0.7), z3=full(9.0 - 0.85), hillslope_length_m=full(241.0), slope=full(0.056), fsa=full(1.0), fse=full(0.0), fsi=full(0.0), coef_recharge=full(0.0), river_bed_depth_m=full(0.8))
    for i in (1, 3):
        p[f"vg_n{i}"], p[f"theta_r{i}"], p[f"vg_alpha{i}"] = full(nn), full(thr), full(al)
    p["soil_profile"] = soil_processes.SoilProfile(processes=(soil_processes.SoilProcess(layer=3, kind="lateral", form="BASE_DUPUIT", params={"factor": full(100.0)}),))
    return p


def one_day(mode, throttle, frost_cm):
    """Un jour de sol à tranches, 10 mm de pluie, sans neige, gel de frost_cm sur un profil à −5 °C au-dessus et +3 °C au-dessous ; rend (écoulement latéral, ruissellement de surface) en mm."""
    settings.override("column.interlayer_conductivity", "harmonic", force=True)
    settings.override("column.slices_saturation_scheme", "newton", force=True)
    settings.override("column.frozen_throttle", throttle, force=True)
    settings.override("column.frozen_infiltration", mode, force=True)
    settings.override("column.saturated_area_exponent", None, force=True)
    n_slices = 6
    soil = DeepSliceSoil(n_slices, 16, frozen_gate_continuous=True)
    p = slice_params(1, n_slices)
    theta1 = 0.6 * p["thetas1"]
    slices = (0.95 * p["thetas3"])[:, None].expand(-1, n_slices).clone()
    n_depth = n_intervalles(9.0, DZ)
    depth = torch.arange(n_depth, dtype=D) * DZ
    profile = torch.where(depth <= frost_cm / 100.0, torch.full_like(depth, -5.0), torch.full_like(depth, 3.0))[None, :]
    column = SimpleNamespace(frost=SimpleNamespace(dz=DZ), deep_soil=soil, deep_slices=n_slices)
    frost_depth = tensor([frost_cm])
    pso = HydrotelColumn._frozen_shares(column, profile, frost_depth, p)
    gate_depth, gate_cover, pso = HydrotelColumn._frozen_infiltration_gate(column, frost_depth, tensor([0.0]), theta1, pso)
    with torch.no_grad():
        surface, lateral, _, _, _, _, _ = soil(theta1, slices, tensor([10.0]), tensor([0.0]), gate_depth, gate_cover, pso, tensor([0.0]), torch.zeros(1, n_slices, dtype=D))
    return float(lateral), float(surface)


def test_twenty_cm_of_frost_close_the_whole_profile_with_the_clone_gate(frost_settings):
    """Constat de l'audit : sous la porte du clone, 20 cm de gel sans neige coupent l'écoulement latéral de tout le profil et font ruisseler toute la pluie."""
    thawed_lateral, _ = one_day("gate", "layer1", 0.0)
    lateral, surface = one_day("gate", "layer1", 20.0)
    assert thawed_lateral > 1.0
    assert lateral < 0.01 * thawed_lateral
    assert surface == pytest.approx(10.0, abs=0.01)


@pytest.mark.parametrize("mode", ["impermeable_fraction", "ice_impedance"])
def test_twenty_cm_of_frost_leave_the_deep_slices_flowing(frost_settings, mode):
    """Avec la part gelée lue par couche, 20 cm de gel sans neige laissent couler les tranches non gelées (au moins 90 % de l'écoulement du sol dégelé) ; la loi de Niu et Yang laisse en outre s'infiltrer une part de la pluie (couche 1 à 60 % de la saturation, glace dans 60 % des pores, part imperméable 0,25)."""
    thawed_lateral, thawed_surface = one_day(mode, "per_layer", 0.0)
    lateral, surface = one_day(mode, "per_layer", 20.0)
    assert lateral > 0.9 * thawed_lateral
    if mode == "impermeable_fraction":
        assert thawed_surface < surface < 5.0


def test_latent_conduction_gradient_is_finite(frost_settings):
    """La part gelée de la couche 1 après 20 jours de froid se dérive par rapport à la diffusivité du champ ; dérivée finie et non nulle."""
    settings.override("column.frost_scheme", "conduction", force=True)
    settings.override("column.frost_latent_heat", True, force=True)
    settings.override("column.frost_latent_range_c", 1.0, force=True)
    alpha = torch.full((3,), 1.6e-7, dtype=D, requires_grad=True)
    frost = Rankinen()
    n_depth = n_intervalles(2.0, DZ)
    profile = torch.full((3, n_depth), 4.0, dtype=D)
    water = torch.full((3, n_depth), 0.3, dtype=D)
    air = tensor([-8.0, -8.0, -8.0])
    for _ in range(20):
        profile, _ = frost(air, air, tensor([0.0, 0.1, 0.3]), profile, 0.15, 0.7, 1.15, alpha=alpha, fs=tensor([2.35] * 3), water_content=water)
    share = frozen_share(profile, DZ, torch.zeros(3, dtype=D), torch.full((3,), 0.3, dtype=D))
    share.sum().backward()
    assert bool(torch.isfinite(alpha.grad).all()) and float(alpha.grad.abs().sum()) > 0.0


def test_impermeable_shape_sets_the_frozen_runoff(frost_settings):
    """Part imperméable de Niu et Yang : à glace égale, une forme plus raide (column.frozen_impermeable_shape) laisse moins d'eau ruisseler sous 20 cm de gel."""
    saved = settings.get("column.frozen_impermeable_shape")
    try:
        _, runoff_default = one_day("impermeable_fraction", "per_layer", 20.0)
        settings.override("column.frozen_impermeable_shape", 8.0, force=True)
        _, runoff_steep = one_day("impermeable_fraction", "per_layer", 20.0)
    finally:
        settings.override("column.frozen_impermeable_shape", saved, force=True)
    assert runoff_steep < runoff_default


@pytest.mark.parametrize("air_c", [4.0, 4.0001, 6.0])
def test_latent_conduction_gradient_survives_single_precision(frost_settings, air_c):
    """En simple précision (celle de l'entraînement), la sensibilité du profil à la diffusivité, α ∂T/∂α en °C, égale celle de la double précision à 0,01 °C près.

    La capacité de la méthode de la corde, (h(T) − h_veille) / (T − T_veille), divisait l'arrondi de l'enthalpie par un pas de quelques
    1e-7 °C : la dérivée variait comme l'arrondi sur le carré du pas, et la diffusivité du gel recevait le plus grand gradient du champ
    sur un sol qui ne gèle pas (2026-12-02). Le profil, lui, était juste. Pire cas : un sol en équilibre avec l'air, pas presque nuls.
    """
    settings.override("column.frost_scheme", "conduction", force=True)
    settings.override("column.frost_latent_heat", True, force=True)
    settings.override("column.frost_latent_range_c", 1.0, force=True)

    def gradient(dtype):
        alpha = torch.full((3,), 1.6e-7, dtype=dtype, requires_grad=True)
        frost = Rankinen()
        n_depth = n_intervalles(2.0, DZ)
        profile = torch.full((3, n_depth), 4.0, dtype=dtype)
        water = torch.full((3, n_depth), 0.3, dtype=dtype)
        air = torch.full((3,), air_c, dtype=dtype)
        snow = torch.tensor([0.0, 0.1, 0.3], dtype=dtype)
        for _ in range(5):
            profile, _ = frost(air, air, snow, profile, 0.15, 0.7, 1.15, alpha=alpha, fs=torch.full((3,), 2.35, dtype=dtype), water_content=water)
        profile.sum().backward()
        return (alpha * alpha.grad).detach().double()

    g32, g64 = gradient(torch.float32), gradient(torch.float64)
    assert float((g32 - g64).abs().max()) <= 1e-2
