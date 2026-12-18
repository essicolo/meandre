"""Banc du lit de la rivière (`column.river_bed_depth`, 2026-12-01).

Défaut corrigé. L'écoulement latéral de Dupuit, q = f T (sin β + 2 h / L) / L, mesurait l'épaisseur saturée h depuis la base de chaque couche ou tranche et prenait toute cette épaisseur pour face de sortie : la rivière était implicitement à la base de chaque couche, pour la couche 3 et les tranches jusqu'au roc. L'eau sous le niveau du lit ne s'écoule pas vers le tronçon. Avec un lit à la profondeur d sous la surface, seule la part saturée au-dessus du lit s'écoule, sous la charge h_b = max(z_nappe − z_lit, 0).

Cas : sol à six tranches de 0,33 m sous une couche 1 de 0,15 m (profil de 2,15 m), loam limoneux de Carsel et Parrish (1988), K_sat 0,6 m/j, versant de 241 m, facteur de versant 6 ; lit à 1,4 m, sous la tranche 4 dont le sommet est à 1,48 m. Les sorties du code d'avant le lit (commit 700352d) sont figées dans tests/data/river_bed_reference.npz par tests/river_bed_cases.py.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from tests import river_bed_cases as c
from meandre.utils import settings
from meandre.vertical import soil_processes as sp
from meandre.vertical.hydrostatic import interpolate, table

D = c.D
BED_M = 1.4
REFERENCE = Path(__file__).parent / "data" / "river_bed_reference.npz"
# Tolérances du banc.
BALANCE_MM = 1e-6  # écart de bilan admis sur 200 jours (mm)
CAPILLARY_RATIO = 0.1  # écoulement latéral admis en un jour, nappe sous le lit, en part de celui sans lit (remontée capillaire au-dessus du lit)
BELOW_BED_SHARE = 0.5  # baisse du stock sous le lit (hors ETR) admise, en part de celle sans lit


@pytest.fixture(autouse=True)
def _recipe(monkeypatch):
    monkeypatch.setenv("MEANDRE_K_ENTRE_COUCHES", "harmonic")
    monkeypatch.setenv("MEANDRE_TRANCHES_SCHEMA_SATURATION", "newton")
    monkeypatch.delenv("MEANDRE_VSA_B", raising=False)
    monkeypatch.delenv("MEANDRE_LIT_RIVIERE", raising=False)


def _below_bed_thickness(p, bed):
    """Épaisseur de chaque tranche sous le lit (m)."""
    dz = float((p["z2"] + p["z3"]) / c.N_SLICES)
    z1 = float(p["z1"])
    return torch.tensor([min(dz, max(0.0, z1 + (i + 1) * dz - bed)) for i in range(c.N_SLICES)], dtype=D)


def test_default_is_no_bed():
    assert settings.get("column.river_bed_depth") == "none"
    assert sp.river_bed_depth(torch.ones(3, dtype=D)) is None


def test_hydraulic_geometry_depth(monkeypatch):
    """d = a A^b, Appalaches de Bieger et al. (2015, tableau 3) : 0,26 m à 1 km², 0,26 × 100^0,287 = 0,98 m à 100 km² ; aire plafonnée si demandé."""
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE", "hydraulic_geometry")
    assert settings.get("column.river_bed_coefficient") == 0.26 and settings.get("column.river_bed_exponent") == 0.287
    d = sp.river_bed_depth(torch.tensor([1.0, 100.0, 1e5], dtype=D))
    assert torch.allclose(d[:2], torch.tensor([0.26, 0.26 * 100.0 ** 0.287], dtype=D))
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE_AIRE_MAX", "2435")
    assert float(sp.river_bed_depth(torch.tensor([1e5], dtype=D))) == pytest.approx(0.26 * 2435.0 ** 0.287)


# (1) Nappe entièrement sous le lit : aucun écoulement latéral de la zone saturée.

def test_slices_thin_profile_above_bed_drains_as_without_bed():
    """Profil mince (Z2 + Z3 = 0,5 m, plancher column.bedrock_depth_min_m de la recette, base à 0,65 m) au-dessus d'un lit à 3 m : tout le profil est au-dessus du lit, la rivière draine comme sans lit (même débit à l'arrondi près), sans singularité. La charge motrice reste h, pas h + (d − z_base) : sous la base fermée il y a le roc, la sortie est au pied du profil."""
    flows = {}
    for bed in (None, 3.0):
        p = c.slice_params()
        p.update(z2=c.f(0.2), z3=c.f(0.3))
        if bed is not None:
            p["river_bed_depth_m"] = c.f(bed)
        out = c.run_slices(p, [0.0, 30.0] + [0.0] * 8, c.f(0.30), torch.full((1, c.N_SLICES), 0.45, dtype=D), etr_slice_mm=0.0, etr1_mm=0.0)
        flows[bed] = torch.stack([o[1] for o in out])
        assert all(torch.isfinite(o[4]).all() for o in out)
    assert float(flows[None].sum()) > 1.0
    assert torch.allclose(flows[3.0], flows[None], rtol=1e-10, atol=0.0)


def test_slices_water_table_below_bed_has_almost_no_lateral_flow():
    """Tranches 5 et 6 saturées (nappe à 1,48 m), tranches 1 à 4 au voisinage de la teneur résiduelle ; un jour sans pluie ni ETR. Sans lit, la zone saturée s'écoule vers la rivière (0,55 mm). Avec le lit à 1,4 m, seule s'écoule l'eau que la remontée capillaire porte dans la tranche 4, au-dessus du lit : un dixième au plus."""
    s0 = torch.tensor([[0.068, 0.068, 0.068, 0.068, 0.45, 0.45]], dtype=D)
    flows = {}
    for bed in (None, BED_M):
        p = c.slice_params()
        if bed is not None:
            p["river_bed_depth_m"] = c.f(bed)
        out = c.run_slices(p, [0.0], c.f(0.10), s0.clone(), etr_slice_mm=0.0, etr1_mm=0.0)
        flows[bed] = float(out[0][1])
    assert flows[None] > 0.1
    assert flows[BED_M] < CAPILLARY_RATIO * flows[None]


def test_layer_water_table_below_bed_has_no_lateral_flow():
    """Couche à seuil de capacité au champ (BASE_DUPUIT, field_capacity) : épaisseur saturée 0,5 m sur une couche dont la base est à 2,15 m, lit à 1,4 m : nappe à 1,65 m, sous le lit, flux nul ; nappe à 1,15 m, flux de la seule épaisseur au-dessus du lit, 0,25 m."""
    theta_fc, ths, z = 0.25, 0.45, 2.0
    def q(h, bed):
        theta = torch.tensor([theta_fc + h / z * (ths - theta_fc)], dtype=D)
        ctx = {"theta": theta, "theta_fc": c.f(theta_fc), "thickness": c.f(z), "k_sat": c.f(0.6 / 24), "sin_slope": c.f(0.05), "porosity": c.f(ths), "hillslope_length_m": c.f(241.0), "hillslope_length_checked": True, "base_depth_m": c.f(2.15), "river_bed_depth_m": None if bed is None else c.f(bed)}
        return float(sp.base_dupuit(ctx, {"factor": 6.0}))
    assert q(0.5, None) > 0.0
    assert q(0.5, BED_M) == 0.0
    assert q(1.0, BED_M) == pytest.approx(q(0.25, None), rel=1e-12)


def test_hydrostatic_table_counts_only_above_bed():
    """Table d'équilibre hydrostatique (couche de 1 m) avec un lit à 0,4 m au-dessus de la base : épaisseur nulle et transmissivité de la seule zone non saturée au-dessus du lit tant que la nappe est sous le lit ; T(lit) = T − 0,4 K_sat quand la nappe est au sommet ; b = 0 redonne la table sans lit."""
    z, ths, thr, alpha, n, ks = c.f(1.0), c.f(0.371), c.f(0.05), c.f(1.5), c.f(2.01), c.f(0.39 / 24)
    tb, tt, hh = table(z, ths, thr, alpha, n, ks)
    tb2, tt2, hh2 = table(z, ths, thr, alpha, n, ks, bed_height=c.f(0.4))
    tb0, tt0, hh0 = table(z, ths, thr, alpha, n, ks, bed_height=c.f(0.0))
    assert torch.equal(tb, tb2)
    assert torch.allclose(tt0, tt, rtol=1e-12, atol=0.0) and torch.equal(hh0, hh)
    for theta in (0.2, 0.3, 0.33):
        t_full, h_full = interpolate(c.f(theta), tb, tt, hh)
        t_bed, h_bed = interpolate(c.f(theta), tb2, tt2, hh2)
        if float(h_full) < 0.4:
            assert float(h_bed) == 0.0
        assert float(t_bed) < float(t_full)
    assert float(tt2[0, -1]) == pytest.approx(float(tt[0, -1] - 0.4 * ks), rel=1e-12)
    assert float(hh2[0, -1]) == pytest.approx(0.6, rel=1e-12)


# (2) Épisode sec de 200 jours avec lit : bilan fermé ; aucune sortie latérale sous le lit, le stock qui s'y trouve ne quitte le profil que par l'ETR ou en remontant au-dessus du lit.

def _dry_spell(bed, etr_slice_mm, days=200):
    p = c.slice_params()
    if bed is not None:
        p["river_bed_depth_m"] = c.f(bed)
    dz = float((p["z2"] + p["z3"]) / c.N_SLICES)
    z1 = float(p["z1"])
    below = _below_bed_thickness(p, BED_M)
    t1, s = c.f(0.30), torch.full((1, c.N_SLICES), 0.44, dtype=D)
    water = lambda t1, s: float(z1 * t1 + (s * dz).sum()) * 1000.0
    w0, b0 = water(t1, s), float((s[0] * below).sum()) * 1000.0
    out = c.run_slices(p, [0.0] * days, t1, s, etr_slice_mm=etr_slice_mm, etr1_mm=0.0, substeps=16)
    t1, s = out[-1][3], out[-1][4]
    lost = sum(float(o[0] + o[1] + o[2]) for o in out) + etr_slice_mm * c.N_SLICES * days
    return dict(balance=water(t1, s) - w0 + lost, below_drop=b0 - float((s[0] * below).sum()) * 1000.0, hypo=sum(float(o[1]) for o in out))


@pytest.mark.parametrize("etr", [0.0, 0.05])
def test_dry_spell_balance_and_storage_below_bed(etr):
    with_bed = _dry_spell(BED_M, etr)
    without = _dry_spell(None, etr)
    assert abs(with_bed["balance"]) < BALANCE_MM
    assert abs(without["balance"]) < BALANCE_MM
    # Sans lit le stock sous 1,4 m se vide vers la rivière ; avec le lit il ne baisse que par l'ETR qui y est prise et par ce qui remonte.
    # Hors ETR prise sous le lit, le stock sous le lit baisse au moins deux fois moins qu'avec la rivière à la base : sans lit 85 mm en 200 jours, avec le lit 27 mm, eau remontée par capillarité dans les tranches au-dessus du lit puis écoulée.
    p = c.slice_params()
    etr_below = etr * float(_below_bed_thickness(p, BED_M).sum() / ((p["z2"] + p["z3"]) / c.N_SLICES)) * 200
    assert without["below_drop"] - etr_below > 10.0
    assert with_bed["below_drop"] - etr_below < BELOW_BED_SHARE * (without["below_drop"] - etr_below)


# (3) Réglage éteint : couches et table identiques au bit ; tranches à l'arrondi près, les tranches ayant changé depuis la référence.

def test_off_matches_the_code_before_the_bed_to_roundoff():
    ref = np.load(REFERENCE)
    # Mesuré le 2026-12-18 sur le poste : écart maximal de 1,110223e-15 sur les tranches, couches et table identiques au bit. La tolérance laisse neuf fois cet écart pour les réordonnancements selon la plateforme ; un effet du lit éteint serait de plusieurs ordres plus grand.
    assert np.allclose(c.slice_case().numpy(), ref["slices_newton"], rtol=0.0, atol=1e-14)
    assert np.array_equal(c.layer_case().numpy(), ref["layers"])
    # La table sans lit suit exactement le code d'avant (la branche du lit ne s'exécute que si bed_height est donné) ; la référence
    # enregistrée en diffère de 1,1e-16 au plus, arrondi de la quadrature selon l'environnement de calcul, d'où la tolérance.
    assert np.allclose(c.table_case().numpy(), ref["table"], rtol=0.0, atol=1e-15)
