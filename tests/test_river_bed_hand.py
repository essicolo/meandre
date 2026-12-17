"""Banc du repère vertical du lit (`column.river_bed_depth = "hand_plus_channel"`) et des tables auxiliaires par tronçon, audit physique du 2026-12-01 (défauts 3 et 11).

Défaut 3. La surface de la colonne est la surface MOYENNE du versant. La relation de pleins bords d = a A^b (Bieger et al. 2015) donne la hauteur des berges au-dessus du fond du chenal ; comptée depuis la surface moyenne, elle place la rivière à 0,8 m sous elle en médiane, quand la hauteur au-dessus du drainage mesurée par tronçon vaut 7,2 m en médiane provinciale. Le repère juste est z_lit = surface moyenne − (HAND moyen + d).

Défaut 11. Les tables par tronçon (profondeur du roc, longueur de versant) laissaient 16 % des tronçons à la médiane de la province, et la longueur de versant atteignait 152 km. Les tables du 2026-12-01 sont reconstruites à leur source ; le banc vérifie leurs règles (fonctions des constructeurs) et, si elles sont présentes, leur couverture.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from meandre.utils import settings
from meandre.vertical import soil_processes as sp

D = torch.float64
ROOT = Path(__file__).resolve().parents[1]
AUX = Path(os.environ.get("MEANDRE_DERIVES", "D:/meandre-data/derives")) / "auxiliaires"
HAND_TABLE = AUX / "profondeur-lit-troncons-20261201.parquet"
LENGTH_TABLE = AUX / "longueur-versant-grhq-20261201.parquet"
BEDROCK_TABLE = AUX / "profondeur-roc-troncons-20261201.parquet"
BASES = Path("D:/meandre-data/quebec")


def _load(rel):
    spec = importlib.util.spec_from_file_location(Path(rel).stem.replace("-", "_"), ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("MEANDRE_LIT_RIVIERE", "MEANDRE_LIT_RIVIERE_AIRE_MAX", "MEANDRE_LIT_RIVIERE_HAND", "MEANDRE_TABLES_TRONCON_ABSENT"):
        monkeypatch.delenv(v, raising=False)


def test_defaults_unchanged():
    """Défauts : pas de lit, médiane pour un tronçon absent (comportement antérieur au bit)."""
    assert settings.get("column.river_bed_depth") == "none"
    assert settings.get("column.auxiliary_table_missing") == "median"
    assert settings.get("column.river_bed_hand_table") is None
    assert sp.river_bed_depth(torch.ones(3, dtype=D)) is None


def test_hand_plus_channel_depth(monkeypatch):
    """Profondeur sous la surface moyenne = HAND + a A^b : 7,2 m de HAND et 100 km² donnent 7,2 + 0,26 × 100^0,287 = 8,18 m ; l'aire est plafonnée comme pour la géométrie hydraulique seule."""
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE", "hand_plus_channel")
    hand = torch.tensor([7.2, 0.0, 24.7], dtype=D)
    d = sp.river_bed_depth(torch.tensor([100.0, 1.0, 1e5], dtype=D), hand_m=hand)
    assert torch.allclose(d[:2], torch.tensor([7.2 + 0.26 * 100.0 ** 0.287, 0.26], dtype=D))
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE_AIRE_MAX", "2435")
    d = sp.river_bed_depth(torch.tensor([1e5], dtype=D), hand_m=torch.tensor([24.7], dtype=D))
    assert float(d) == pytest.approx(24.7 + 0.26 * 2435.0 ** 0.287)
    with pytest.raises(ValueError):
        sp.river_bed_depth(torch.tensor([100.0], dtype=D))
    with pytest.raises(ValueError):
        sp.river_bed_depth(torch.tensor([100.0], dtype=D), hand_m=torch.tensor([float("nan")], dtype=D))


def _dupuit(bed, h):
    """Couche du profil jusqu'au roc, base à 9 m (médiane de la carte du roc), loam : K_sat 0,25 m/j, versant de 241 m, pente 5,6 %, facteur 100. h : épaisseur saturée depuis la base (m)."""
    porosity, fc = 0.43, 0.25
    z = 9.0 - 0.15
    theta = torch.tensor([fc + (porosity - fc) * h / z], dtype=D)
    ctx = dict(theta=theta, porosity=torch.tensor([porosity], dtype=D), theta_fc=torch.tensor([fc], dtype=D), thickness=torch.tensor([z], dtype=D), k_sat=torch.tensor([0.25 / 24.0], dtype=D), sin_slope=torch.tensor([np.sin(np.arctan(0.056))], dtype=D), hillslope_length_m=torch.tensor([241.0], dtype=D), base_depth_m=torch.tensor([9.0], dtype=D), river_bed_depth_m=None if bed is None else torch.tensor([bed], dtype=D))
    return float(sp.base_dupuit(ctx, dict(factor=100.0))) * 24.0 * 1000.0  # mm/j


def test_water_table_above_valley_bottom_drains(monkeypatch):
    """Nappe à 3 m sous la surface moyenne (6 m saturés au-dessus de la base à 9 m), HAND 7,2 m, aire 10 km². Sous le lit de pleins bords seul (0,50 m) la nappe est sous la rivière et le versant ne se vide pas ; sous HAND + d (7,70 m) elle est 4,7 m au-dessus de la rivière et se vide."""
    area = torch.tensor([10.0], dtype=D)
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE", "hydraulic_geometry")
    d_channel = float(sp.river_bed_depth(area))
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE", "hand_plus_channel")
    d_valley = float(sp.river_bed_depth(area, hand_m=torch.tensor([7.2], dtype=D)))
    assert d_channel == pytest.approx(0.26 * 10.0 ** 0.287)
    assert d_valley == pytest.approx(7.2 + d_channel)
    assert _dupuit(d_channel, 6.0) == 0.0
    assert _dupuit(d_valley, 6.0) > 1.0  # mm/j : quelques mm/j, ordre d'un débit de base de crue
    # Nappe sous la rivière dans les deux repères : rien ne sort.
    assert _dupuit(d_valley, 1.0) == 0.0


def test_hand_reader(tmp_path, monkeypatch):
    """Lecture de la table par coordonnées ; un tronçon absent prend la médiane de la table (défaut) ou arrête (« error »)."""
    from meandre.vertical.hydrotel_column import river_bed_hand_at
    path = tmp_path / "hand.parquet"
    pl.DataFrame({"lon": [-72.0, -71.0, -70.0], "lat": [46.0, 46.5, 47.0], "river_depth_m": [2.0, 6.0, 10.0]}).write_parquet(path)
    monkeypatch.setenv("MEANDRE_LIT_RIVIERE_HAND", str(path))
    coords = torch.tensor([[-71.0, 46.5], [-60.0, 50.0]], dtype=torch.float32)
    assert river_bed_hand_at(coords).tolist() == [6.0, 6.0]
    monkeypatch.setenv("MEANDRE_TABLES_TRONCON_ABSENT", "error")
    with pytest.raises(ValueError):
        river_bed_hand_at(coords)
    assert river_bed_hand_at(coords[:1]).tolist() == [6.0]


def test_hillslope_length_rules():
    """Règles de la table des longueurs : GRHQ gardé s'il ne dépasse pas A_local / 2 l ; borné par elle sinon ; non fini ou lac : médiane des voisins, bornée pour une rivière."""
    mod = _load("experiments/topographic-index/build_hillslope_length_table.py")
    lon = [-72.0 + 0.01 * i for i in range(8)]
    nodes = pl.DataFrame({"lon": lon, "lat": [46.0] * 8, "is_lake": [False] * 7 + [True], "physitel_m": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1500.0, 100.0, None], "grhq_raw_m": [200.0, 300.0, 250.0, 151633.0, float("inf"), float("nan"), None, None]})
    out = mod.correct(nodes, 3)
    L = out["longueur_versant_grhq_m"].to_list()
    assert out["source"].to_list() == ["grhq", "grhq", "grhq", "physitel_bound", "neighbours", "neighbours", "neighbours", "neighbours"]
    assert L[:4] == [200.0, 300.0, 250.0, 1000.0]
    assert L[4] == 250.0 and L[5] == 250.0  # médiane des trois rivières valides
    assert L[6] == 100.0  # médiane 250 bornée par A_local / 2 l = 100 m
    assert L[7] == 250.0  # lac : pas de borne PHYSITEL


def test_bedrock_neighbour_fill():
    """Tronçon sans cellule de la carte du roc : médiane des k voisins cartographiés les plus proches."""
    mod = _load("experiments/bedrock-depth/build_depth_to_bedrock.py")
    n = 6
    nodes = pl.DataFrame({"node_id": list(range(n)), "lon": [-72.0, -71.99, -71.98, -71.5, -71.49, -71.985], "lat": [46.0] * n, "n_cells": [3, 3, 3, 3, 3, None], "source": ["map"] * 5 + [None], **{c: [2.0, 4.0, 6.0, 20.0, 30.0, None] for c in mod.DEPTH_COLUMNS}})
    out = mod.fill_from_neighbours(nodes, 3).sort("node_id")
    assert out["source"].to_list()[-1] == "neighbours"
    assert out["depth_to_bedrock_m"].to_list()[-1] == 4.0


@pytest.mark.skipif(not (HAND_TABLE.exists() and LENGTH_TABLE.exists() and BEDROCK_TABLE.exists() and BASES.exists()), reason="tables du 2026-12-01 ou bases absentes")
def test_tables_cover_every_reach():
    """Tables du 2026-12-01 : tous les tronçons des bases (lacs compris) présents par leurs coordonnées, aucune longueur de versant au-delà de 10 km ni au-delà de A_local / 2 l pour une rivière, aucune valeur non finie."""
    import duckdb
    key = lambda d: d.with_columns((pl.col("lon").cast(pl.Float64).round(4) * 1e6 + pl.col("lat").cast(pl.Float64).round(4)).alias("k"))
    nodes = pl.concat([key(pl.from_arrow(duckdb.connect(str(b), read_only=True).sql("select lon, lat from nodes").arrow())) for b in sorted(BASES.glob("*.duckdb"))])
    for path, col in ((HAND_TABLE, "river_depth_m"), (LENGTH_TABLE, "longueur_versant_grhq_m"), (BEDROCK_TABLE, "depth_to_bedrock_m")):
        t = key(pl.read_parquet(path))
        assert nodes.join(t, on="k", how="anti").height == 0, path.name
        assert t[col].is_finite().all(), path.name
    L = pl.read_parquet(LENGTH_TABLE)
    assert L["longueur_versant_grhq_m"].max() < 1e4
    rivers = L.filter(pl.col("longueur_versant_physitel_m").is_not_null())
    assert (rivers["longueur_versant_grhq_m"] <= rivers["longueur_versant_physitel_m"] * (1 + 1e-9)).all()
