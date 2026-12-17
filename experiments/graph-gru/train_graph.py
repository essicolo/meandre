"""Modèle de graphe à stocks commandés par une GRU, entraîné sur les tronçons en amont des stations (plan du 2026-12-09, `.data/graph-gru/plan.md`).

Par tronçon, la cellule `meandre.vertical.gated_stores` (neige, zone racinaire, versant, nappe, bilan fermé, ETR bornée par l'ETP, pompage pris dans la nappe). Les eaux libres reçoivent la pluie et évaporent à l'ETP ; le déficit est pris sur l'écoulement du tronçon. L'écoulement latéral est routé sur le graphe par l'opérateur de Muskingum de meandre (coefficients gelés, K = longueur / célérité) ; les lacs routés relâchent selon la loi de tarage de troncon.trl sur leur stock de la veille, et leur stock n'est PAS détaché : le gradient des stations en aval traverse les lacs. Les prélèvements et rejets de surface entrent au tronçon.

Perte : la perte de débit du banc (sept termes, `fit_basins.training_loss`) sur les stations d'entraînement, plus trois cibles auxiliaires (plan, tableau des données) : neige de NEISIM, temps de vidange des jours secs d'été, part ruisselée des orages d'été. Jugement : perte du banc sur 2019-2021 (`validation_table`), sur les stations écartées du pli.

Usage : python train_graph.py <config.toml> <dossier de sortie> --fold k|all [--epochs n] [--max-batches m] [--device cuda]
"""
import argparse
import math
import sys
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import nuee
import polars as pl
import torch
from torch.utils.checkpoint import checkpoint

torch._dynamo.config.cache_size_limit = 64  # un graphe compilé par structure de lot (nombre d'étages du routage)

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "learned-column"))
sys.path.insert(0, str(REPO / "experiments" / "water-table-column"))
from fit_basins import training_loss, validation_table  # noqa: E402
from fit_hillslope import storm_targets, storm_term  # noqa: E402
from meandre.routing.graph import RiverGraph, _topological_sort  # noqa: E402
from meandre.routing.kinematic import MuskingumCunge  # noqa: E402
from meandre.routing.operator_routing import build_operator_state, build_operator_topo  # noqa: E402
from meandre.vertical.gated_stores import GROUNDWATER, SNOW, GatedStores, GatedStoresConfig  # noqa: E402

SECONDS_PER_DAY = 86400.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── Données ──────────────────────────────────────────────────────────────────

def upstream_sets(edge_index, station_nodes, n_nodes):
    parents = [[] for _ in range(n_nodes)]
    for s, d in edge_index.T:
        parents[d].append(s)
    sets = []
    for node in station_nodes:
        seen = {int(node)}
        stack = [int(node)]
        while stack:
            u = stack.pop()
            for p in parents[u]:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        sets.append(np.array(sorted(seen)))
    return sets


def independent_groups(sets):
    """Groupes de stations dont les ensembles amont se touchent (union-find) ; chaque groupe est un sous-graphe fermé vers l'amont."""
    n = len(sets)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for i, s in enumerate(sets):
        for node in s.tolist():
            if node in owner:
                parent[root(i)] = root(owner[node])
            else:
                owner[node] = i
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return [(st, np.unique(np.concatenate([sets[i] for i in st]))) for st in groups.values()]


def auxiliary_attributes(aux_dir, territory, local_id):
    """Attributs tirés des données auxiliaires, par tronçon : SIIGSOL (texture en ilr et matière organique de six horizons), profondeur du roc, longueur de versant, indice topographique du LiDAR, drainage IRDA, profondeur du lit."""
    key = pl.DataFrame({"t": territory, "id": local_id.astype(np.int64)})
    tables = [
        ("siigsol-troncons.parquet", "region", "troncon", [c for c in pl.read_parquet_schema(f"{aux_dir}/siigsol-troncons.parquet") if c.startswith(("texture_ilr", "log_matiere"))], None),
        ("profondeur-roc-troncons-20261201.parquet", "territory", "node_id", ["depth_to_bedrock_m"], "log1p"),
        ("longueur-versant-grhq-20261201.parquet", "territoire", "node_id", ["longueur_versant_grhq_m"], "log"),
        ("humidite-lidar-troncons.parquet", "region", "troncon", ["twi_moyenne", "twi_q90", "twi_part_sup_10"], None),
        ("irda-drainage-troncons.parquet", "region", "troncon", ["drainage"], None),
        ("profondeur-lit-troncons-20261201.parquet", "territory", "node_id", ["river_depth_m"], "log1p"),
    ]
    cols, names = [], []
    for file, tcol, icol, wanted, transform in tables:
        d = pl.read_parquet(f"{aux_dir}/{file}").select([pl.col(tcol).alias("t"), pl.col(icol).cast(pl.Int64).alias("id")] + wanted)
        joined = key.join(d, on=["t", "id"], how="left")
        assert joined.height == key.height, file
        for c in wanted:
            v = joined[c].cast(pl.Float64).to_numpy()
            if transform == "log1p":
                v = np.log1p(np.maximum(v, 0.0))
            elif transform == "log":
                v = np.log(np.maximum(v, 1.0))
            cols.append(v)
            names.append(c)
    return np.stack(cols, 1), names


def load(cfg, fold, whole=False):
    """Jeu d'entraînement : tronçons en amont des stations, jusqu'à la fin de la validation. Avec `whole`, tout le domaine (un groupe par arbre d'exutoire) et toute la série, pour la passe provinciale."""
    root = Path(cfg["data"]["root"])
    dates = np.load(root / "dates.npy")
    days = pd.DatetimeIndex(dates)
    g = np.load(root / "graph.npz")
    st = np.load(root / "stations.npz")
    ids = [str(s) for s in st["station_ids"]]
    edge_index = g["edge_index"]
    n_all = g["topo_order"].shape[0]
    if whole:
        outlets = np.setdiff1d(np.arange(n_all), edge_index[0])
        station_of = {int(n_): i for i, n_ in enumerate(st["station_idx"])}
        groups = [([station_of[int(n_)] for n_ in tree if int(n_) in station_of], tree) for tree in upstream_sets(edge_index, outlets, n_all)]
        nodes = np.arange(n_all)
        assert sum(t.size for _, t in groups) == n_all, "les arbres d'exutoire ne partitionnent pas le domaine"
        end = len(dates)
        log(f"domaine entier : {n_all} tronçons, {len(groups)} arbres d'exutoire, plus grand {max(t.size for _, t in groups)}")
    else:
        sets = upstream_sets(edge_index, st["station_idx"], n_all)
        groups = independent_groups(sets)
        nodes = np.unique(np.concatenate([n_ for _, n_ in groups]))
        log(f"{len(ids)} stations, {len(groups)} groupes indépendants, {nodes.size} tronçons en amont ; plus grand groupe {max(n_.size for _, n_ in groups)}")
        end = int(np.searchsorted(dates, np.datetime64(cfg["period"]["val_end"]), side="right"))
    t0 = time.time()
    if whole:
        forcing = np.load(root / "forcing.npy", mmap_mode="r")
        etp = np.load(root / "etp.npy", mmap_mode="r")
    elif (root / "upstream_nodes.npy").exists():  # jeu réduit d'export_upstream.py
        assert np.array_equal(np.load(root / "upstream_nodes.npy"), nodes), "jeu réduit fait pour d'autres tronçons"
        forcing = np.ascontiguousarray(np.load(root / "forcing_upstream.npy", mmap_mode="r")[:end])
        etp = np.ascontiguousarray(np.load(root / "etp_upstream.npy", mmap_mode="r")[:end])
    else:
        forcing = np.ascontiguousarray(np.load(root / "forcing.npy", mmap_mode="r")[:end][:, nodes, :])
        etp = np.ascontiguousarray(np.load(root / "etp.npy", mmap_mode="r")[:end][:, nodes])
    log(f"forçage chargé : {forcing.shape} en {time.time() - t0:.0f} s")
    names = [d["name"] for d in __import__("json").loads((root / "forcing_names.json").read_text(encoding="utf-8"))]
    static_names = [d["name"] for d in __import__("json").loads((root / "static_names.json").read_text(encoding="utf-8"))]
    static = np.load(root / "static.npy")
    keep_cols = [i for i, n_ in enumerate(static_names) if n_ not in cfg["data"]["excluded_static"]]
    aux, aux_names = auxiliary_attributes(cfg["data"]["auxiliary"], g["territory"], g["local_node_id"])
    # Occupation du sol : composition en log-ratios isométriques (consigne d'Essi), zéros remplacés multiplicativement
    cover = cfg["data"]["cover_parts"]
    parts = np.clip(np.nan_to_num(static[:, [static_names.index(c) for c in cover]]), 0.0, None)
    parts = parts + (parts.sum(1, keepdims=True) <= 0)  # tronçon sans occupation déclarée : composition uniforme
    cover_ilr = np.asarray(nuee.ilr(nuee.multiplicative_replacement(parts / parts.sum(1, keepdims=True), delta=cfg["data"]["cover_zero_delta"])))
    x = np.concatenate([static[:, keep_cols], cover_ilr, aux], 1).astype(np.float64)
    x_names = [static_names[i] for i in keep_cols] + [f"occupation_ilr_{k + 1}" for k in range(cover_ilr.shape[1])] + aux_names
    x = (x - np.nanmean(x, 0)) / np.maximum(np.nanstd(x, 0), 1e-6)
    x = np.nan_to_num(x, nan=0.0)
    n_freq = cfg["data"].get("position_frequencies", 0)
    if n_freq > 0:  # champ spatial : position du tronçon en encodage de Fourier (projection isotrope en km autour du centre du domaine), ajoutée aux attributs sans centrage
        lat0 = float(np.mean(g["lat"]))
        east = (g["lon"] - float(np.mean(g["lon"]))) * math.cos(math.radians(lat0)) * cfg["data"]["km_per_degree"] / cfg["data"]["position_scale_km"]
        north = (g["lat"] - lat0) * cfg["data"]["km_per_degree"] / cfg["data"]["position_scale_km"]
        xy = np.stack([east, north], 1).astype(np.float64)
        waves = [f(math.pi * 2.0 ** k * xy) for k in range(n_freq) for f in (np.sin, np.cos)]
        x = np.concatenate([x, xy] + waves, 1)
        x_names = x_names + ["position_est", "position_nord"] + [f"position_{f}_{k}_{a}" for k in range(n_freq) for f in ("sin", "cos") for a in ("est", "nord")]
    log(f"{len(x_names)} attributs : " + ", ".join(x_names))
    code_distance = None
    cfg["_n_stations"] = len(ids)
    if cfg["cell"].get("basin_codes", False):  # champ spatial par noyau : distance de chaque tronçon au bassin de chaque station (nulle à l'intérieur), en km, projection isotrope
        from scipy.spatial import cKDTree
        lat0 = float(np.mean(g["lat"]))
        km = np.stack([(g["lon"] - float(np.mean(g["lon"]))) * math.cos(math.radians(lat0)), g["lat"] - lat0], 1) * cfg["data"]["km_per_degree"]
        code_distance = np.empty((km.shape[0], len(ids)), np.float32)
        basins = upstream_sets(g["edge_index"], st["station_idx"], km.shape[0])
        if cfg["cell"]["kernel_residual_basins"]:  # chaque tronçon appartient au plus petit bassin jaugé qui le contient : la distance se mesure au sous-bassin résiduel de la station (son bassin moins ceux des stations en amont), pour que deux bassins emboîtés ne se partagent pas les mêmes tronçons
            owner = np.full(km.shape[0], -1)
            for s in np.argsort([-m.size for m in basins]):
                owner[basins[s]] = s
            residual = [np.flatnonzero(owner == s) for s in range(len(basins))]
            basins = [r if r.size else b for r, b in zip(residual, basins)]  # deux stations sur le même tronçon : la seconde garde son bassin entier
        for s, members in enumerate(basins):
            code_distance[:, s] = cKDTree(km[members]).query(km)[0]
        log(f"champ par noyau : distance des {km.shape[0]} tronçons aux bassins des {len(ids)} stations, médiane au bassin le plus proche {np.median(code_distance.min(1)):.1f} km")
    # Plis : stations écartées du banc de colonne (colonne « ecartee » des validations du pli k)
    held = np.zeros(len(ids), bool)
    if fold != "all":
        t = pd.read_csv(Path(cfg["data"]["bench_folds"]) / f"c9_{fold}.csv", index_col=0)
        out = set(t.index[t["ecartee"]])
        held = np.array([s in out for s in ids])
    log(f"pli {fold} : {int(held.sum())} stations écartées")
    return dict(dates=dates, days=days, g=g, st=st, ids=ids, groups=groups, nodes=nodes, forcing=forcing, etp=etp, forcing_names=names, static=x, static_names=x_names, held=held, end=end, code_distance_km=code_distance)


# ── Routage ──────────────────────────────────────────────────────────────────

class Router:
    """Opérateur de Muskingum en mode à lacs décalés, sur un sous-graphe ; lacs à loi de tarage, stock gardé dans le gradient."""

    def __init__(self, cfg, g, nodes, device):
        n = nodes.size
        pos = -np.ones(g["topo_order"].shape[0], np.int64)
        pos[nodes] = np.arange(n)
        e = g["edge_index"]
        keep = (pos[e[0]] >= 0) & (pos[e[1]] >= 0)
        edges = torch.tensor(pos[e[:, keep]], dtype=torch.long)
        is_lake = torch.tensor(g["is_lake"][nodes])
        graph = RiverGraph(edge_index=edges, edge_attr=torch.zeros(edges.shape[1], 1), topo_order=_topological_sort(edges, n), is_lake=is_lake, travel_time_days=torch.ones(edges.shape[1], dtype=torch.long))
        r = cfg["routing"]
        self.topo = build_operator_topo(graph, lagged=True, max_block=r["operator_block"])
        K = torch.tensor(g["reach_length_m"][nodes] / r["celerity_m_s"], dtype=torch.float64)
        if r["scheme"] == "travel_time":
            # réservoir linéaire journalier par tronçon : Q(t) = (1 − g) entrée(t) + g Q(t−1), g = tau / (1 + tau), retard moyen exactement tau = longueur / célérité, en jours ; une impulsion arrive à l'exutoire, en centre de masse, à la somme des temps de parcours
            tau = K / SECONDS_PER_DAY
            c2 = tau / (1.0 + tau)
            c01, substeps = 1.0 - c2, 1
        else:
            # Muskingum à sous-pas d'entrée constante : sous K de quelques heures, retard journalier nul (réservoir sans translation)
            mc = MuskingumCunge(n_substeps=r["substeps"])
            c01, c2 = mc.precompute_coefficients(K, torch.full_like(K, r["muskingum_x"]))
            substeps = r["substeps"]
        op = build_operator_state(self.topo, c01, c2, substeps)
        self.alpha, self.gamma, self.beta = op.alpha.to(device), op.gamma.to(device), op.beta.to(device)
        self.tau_days = (K / SECONDS_PER_DAY).to(device)  # temps de parcours à la célérité déclarée, en jours
        self.scheme = r["scheme"]
        self.W = [w.to(device) for w in op.W]
        t = self.topo
        self.stages = []
        for k in range(t.n_stages):
            lo, hi = t.riv_offsets[k], t.riv_offsets[k + 1]
            kl, kh = t.known_offsets[k], t.known_offsets[k + 1]
            self.stages.append((t.riv_idx[lo:hi].to(device), t.known_src_glob[kl:kh].to(device), t.known_dst_pos[kl:kh].to(device), hi - lo))
        self.lake_idx = t.lake_idx.to(device)
        self.lake_in_src = t.lake_in_src_glob.to(device)
        self.lake_in_dst = t.lake_in_dst_pos.to(device)
        li = t.lake_idx.numpy()
        area = g["lake_area_km2"][nodes][li] if "lake_area_km2" in g.files else np.full(li.size, np.nan)
        coef = g["lake_rating_coefficient"][nodes][li] if "lake_rating_coefficient" in g.files else np.full(li.size, np.nan)
        expo = g["lake_rating_exponent"][nodes][li] if "lake_rating_exponent" in g.files else np.full(li.size, np.nan)
        rated = np.isfinite(area) & np.isfinite(coef) & (area > 0)
        area_m2 = np.where(rated, area, np.nan_to_num(area, nan=1.0)) * 1e6
        area_m2 = np.maximum(np.nan_to_num(area_m2, nan=1e6), 1.0)
        self.lake_area_m2 = torch.tensor(area_m2, dtype=torch.float32, device=device)
        self.lake_k = torch.tensor(np.where(rated, coef / area_m2, r["lake_k_default"]), dtype=torch.float32, device=device)  # Q = c h^k, k_lake = c / A (pilote)
        self.lake_beta = torch.tensor(np.where(rated & np.isfinite(expo), expo, r["lake_beta_default"]), dtype=torch.float32, device=device)
        self.n = n
        self._step = torch.compile(route_day, dynamic=False) if r["compile_step"] else route_day

    def operator(self, celerity_factor):
        """Opérateur du schéma à temps de parcours pour une célérité multipliée par `celerity_factor` (N,) : temps de parcours divisé d'autant. Différentiable."""
        assert self.scheme == "travel_time", "la célérité apprise n'est codée que pour le schéma à temps de parcours"
        tau = self.tau_days / celerity_factor.double()
        c2 = tau / (1.0 + tau)
        op = build_operator_state(self.topo, 1.0 - c2, c2, 1)
        return op.W, op.alpha, op.gamma, op.beta

    def step(self, q_lat, q_prev, net_w, lake_s, op=None):
        """Un jour. Débits en m³/s, stock des lacs en m³. Rend le débit sortant de chaque tronçon et le stock des lacs en fin de jour. `op` : (W, alpha, gamma, beta) d'une célérité apprise, sinon l'opérateur de la célérité déclarée."""
        W, alpha, gamma, beta = (self.W, self.alpha, self.gamma, self.beta) if op is None else op
        return self._step(q_lat, q_prev, net_w, lake_s, self.stages, W, alpha, gamma, beta, self.lake_idx, self.lake_in_src, self.lake_in_dst, self.lake_area_m2, self.lake_k, self.lake_beta)


def route_day(q_lat, q_prev, net_w, lake_s, stages, W, alpha, gamma, beta, lake_idx, lake_in_src, lake_in_dst, lake_area_m2, lake_k, lake_beta):
    """Un jour de routage : lacs d'abord (sortie tirée du stock de la veille), puis les étages de l'opérateur de Muskingum, puis le bilan des lacs."""
    q = torch.zeros_like(q_lat)
    if lake_idx.numel():
        depth = torch.clamp(lake_s, min=0.0) / lake_area_m2
        release = lake_k * (depth + 1e-12) ** lake_beta * lake_area_m2
        q = q.index_put((lake_idx,), torch.minimum(release, torch.clamp(lake_s, min=0.0) / SECONDS_PER_DAY))
    for (ri, ksrc, kdst, nk), w in zip(stages, W):
        if nk == 0:
            continue
        known = q_lat.new_zeros(nk).index_add(0, kdst, q[ksrc]) if ksrc.numel() else q_lat.new_zeros(nk)
        rhs = alpha[ri] * (known + net_w[ri]) + gamma[ri] * q_prev[ri] + beta[ri] * q_lat[ri]
        q = q.index_put((ri,), torch.relu(w @ rhs))  # un tronçon asséché par les prélèvements sort 0 (le pilote résout l'ensemble actif ; ici l'écart reste local)
    if lake_idx.numel():
        inflow = q_lat.new_zeros(lake_idx.numel()).index_add(0, lake_in_dst, q[lake_in_src]) if lake_in_src.numel() else q_lat.new_zeros(lake_idx.numel())
        lake_s = torch.clamp(lake_s + (inflow + q_lat[lake_idx] + net_w[lake_idx] - q[lake_idx]) * SECONDS_PER_DAY, min=0.0)
    return q, lake_s


# ── Modèle ───────────────────────────────────────────────────────────────────

class GraphModel(torch.nn.Module):
    def __init__(self, cfg, n_forcing, n_static):
        super().__init__()
        c = cfg["cell"]
        self.cell = GatedStores(GatedStoresConfig(n_forcing=n_forcing, n_static=n_static, hidden=c["hidden"], latent_dim=c["latent_dim"], static_hidden=c["static_hidden"], n_monotone=c["n_monotone"], root_capacity_mm=c["root_capacity_mm"], hillslope_capacity_mm=c["hillslope_capacity_mm"], hillslope_max_residence_days=c["hillslope_max_residence_days"], groundwater_exponent=cfg["_groundwater_exponent"], groundwater_storage_ref_mm=c["groundwater_storage_ref_mm"], groundwater_baseflow_ref_mm_day=c["groundwater_baseflow_ref_mm_day"], groundwater_rate_log_range=c["groundwater_rate_log_range"], capacity_log_range=c["capacity_log_range"], temperature_scale_c=c["temperature_scale_c"], groundwater_floor_mm=c["groundwater_floor_mm"], gate_chunk_days=c["gate_chunk_days"], compile_step=c["compile_step"], split_reads_hillslope=c["split_reads_hillslope"], gru_reads_stores=c["gru_reads_stores"], snow_scale_mm=c["snow_scale_mm"], mass_cells=c["mass_cells"], mass_output_bias=c["mass_output_bias"], gru_reads_groundwater=c["gru_reads_groundwater"], groundwater_et_gate=c.get("groundwater_et_gate", False), groundwater_et_bias=c["groundwater_et_bias"] if c.get("groundwater_et_gate", False) else 0.0, groundwater_rate_extra_log_range=c.get("groundwater_rate_extra_log_range", 0.0)))  # porte de l'évaporation prise à la nappe : absente des configurations antérieures, éteinte
        with torch.no_grad():
            if c["mass_cells"] > 0:  # cellules de masse : seules les deux portes de neige reprennent leur biais déclaré, les autres gardent celui de la cellule
                self.cell.gate_head.bias[:2].copy_(torch.tensor(c["initial_gate_bias"][:2]))
            else:
                self.cell.gate_head.bias.copy_(torch.tensor(c["initial_gate_bias"]))
        self.open_water_store = c["open_water_store"]
        self.pumping_deficit_from_river = c["pumping_deficit_from_river"]
        self.use_basin_codes = c.get("basin_codes", False)
        if self.use_basin_codes:  # champ spatial par noyau : un vecteur appris par bassin jaugé, moyenné sur chaque tronçon par un noyau gaussien de la distance au bassin ; loin de tout bassin jaugé le vecteur s'annule (plancher du dénominateur) et les lois reviennent à celles des attributs
            self.basin_codes = torch.nn.Parameter(torch.zeros(cfg["_n_stations"], c["latent_dim"]))
            self.log_kernel_length = torch.nn.Parameter(torch.tensor(math.log(c["kernel_length_km"])))
            self.register_buffer("code_active", torch.ones(cfg["_n_stations"], dtype=torch.bool))  # stations dont le vecteur est appris : celles qui entrent dans la perte
            self.kernel_floor = c["kernel_floor"]
            self.code_keep = None  # masque des vecteurs gardés pour le lot en cours (abandon à l'entraînement) ; None : tous
        if self.open_water_store:  # temps de séjour de l'eau libre hors lacs routés, appris, borné autour de la valeur déclarée
            self.log_open_water = torch.nn.Parameter(torch.zeros(()))
            self.open_water_ref_days = c["open_water_residence_days"]
            self.open_water_log_range = c["open_water_residence_log_range"]
        self.learn_celerity = cfg["routing"].get("learn_celerity", False)  # absente des configurations antérieures : célérité fixe
        if self.learn_celerity:  # célérité du routage par tronçon, tirée du vecteur des lois ; tête nulle au départ : la célérité déclarée partout
            self.celerity_head = torch.nn.Linear(c["latent_dim"], 1)
            torch.nn.init.zeros_(self.celerity_head.weight)
            torch.nn.init.zeros_(self.celerity_head.bias)
            self.celerity_log_range = cfg["routing"]["celerity_log_range"]

    def celerity_factor(self, latent):
        """Facteur de la célérité de chaque tronçon sur la célérité déclarée, borné à exp(± celerity_log_range)."""
        return torch.exp(self.celerity_log_range * torch.tanh(self.celerity_head(latent).squeeze(-1)))

    def reach_code(self, distance_km):
        """Vecteur de chaque tronçon : moyenne des vecteurs des bassins jaugés, pondérée par un noyau gaussien de la distance au bassin."""
        active = self.code_active if self.code_keep is None else self.code_active & self.code_keep
        weight = torch.exp(-0.5 * (distance_km / torch.exp(self.log_kernel_length)) ** 2) * active.to(distance_km.dtype)
        return weight @ self.basin_codes / (weight.sum(1, keepdim=True) + self.kernel_floor)

    def open_water_residence_days(self):
        return self.open_water_ref_days * torch.exp(self.open_water_log_range * torch.tanh(self.log_open_water))


class Batch:
    """Un lot de groupes de bassins entiers : tronçons, routage, stations, entrées sur la carte."""

    def __init__(self, cfg, D, group_ids, device, norm):
        st = D["st"]
        g = D["g"]
        station_ids = sorted(i for gi in group_ids for i in D["groups"][gi][0])
        nodes = np.unique(np.concatenate([D["groups"][gi][1] for gi in group_ids]))
        self.global_nodes = nodes
        local = np.searchsorted(D["nodes"], nodes)
        self.router = Router(cfg, g, nodes, device)
        pos = -np.ones(g["topo_order"].shape[0], np.int64)
        pos[nodes] = np.arange(nodes.size)
        self.stations = np.array(station_ids)
        self.station_node = torch.tensor(pos[st["station_idx"][self.stations]], device=device)
        f = torch.tensor(D["forcing"][:, local, :])
        etp = torch.tensor(D["etp"][:, local])
        names = D["forcing_names"]
        precip = f[..., names.index("P")]
        temp = 0.5 * (f[..., names.index("Tmin")] + f[..., names.index("Tmax")])
        doy = torch.tensor(D["days"][:D["end"]].dayofyear.to_numpy(), dtype=torch.float32)
        season = torch.stack([torch.sin(2 * math.pi * doy / 365.25), torch.cos(2 * math.pi * doy / 365.25)], -1)[:, None, :].expand(-1, nodes.size, -1)
        raw = torch.cat([f, etp[..., None]], -1)
        x = (raw - norm[0]) / norm[1]
        self.inputs = torch.cat([x, season], -1).to(device)
        self.precip, self.temp, self.etp = precip.to(device), temp.to(device), etp.to(device)
        self.static = torch.tensor(D["static"][nodes], dtype=torch.float32, device=device)
        self.code_distance = torch.tensor(D["code_distance_km"][nodes], dtype=torch.float32, device=device) if D.get("code_distance_km") is not None else None
        area = g["area_km2_local"][nodes]
        self.area_km2 = torch.tensor(area, dtype=torch.float32, device=device)
        lake_share = np.where(g["is_lake"][nodes], 0.0, 0.0)
        names_s = D["static_raw_names"]
        fw = D["static_raw"][nodes, names_s.index("f_water_raw")] if "f_water_raw" in names_s else lake_share
        if cfg["cell"]["open_water_in_cell"]:  # eau libre hors lacs routés traitée par la cellule comme le reste du tronçon (la GRU lit la fraction de lacs et les attributs des milieux humides) ; seuls les lacs routés gardent la pluie directe
            fw = np.where(g["is_lake"][nodes], fw, 0.0)
        self.f_water = torch.tensor(np.clip(np.nan_to_num(fw), 0.0, 1.0), dtype=torch.float32, device=device)
        T = precip.shape[0]
        pump = np.zeros((T, nodes.size), np.float32)
        surf = np.zeros((T, nodes.size), np.float32)
        w = D["withdrawals"]
        for nodes_key, val_key, target, sign in (("gw_nodes", "gw_mm_per_day", pump, -1.0), ("surface_nodes", "surface_m3s", surf, 1.0)):
            p = pos[w[nodes_key]]
            ok = p >= 0
            if ok.any():
                target[:, p[ok]] = sign * w[val_key][:T][:, ok]
        if cfg["data"].get("withdrawals_backfill", False):  # absente des configurations antérieures, qui n en avaient pas ; jours antérieurs au premier relevé (la mise en régime) : mêmes jours de l'année du premier relevé, pour que la nappe parte d'un état déjà pompé
            recorded = np.flatnonzero(np.any(np.abs(w["gw_m3s"][:T]) > 0, axis=1) | np.any(np.abs(w["surface_m3s"][:T]) > 0, axis=1))
            first = int(recorded[0]) if recorded.size else 0
            if first > 0:
                src = first + (np.arange(first) - first) % cfg["data"]["days_per_year"]
                pump[:first] = pump[src]
                surf[:first] = surf[src]
        land_share = torch.clamp(1.0 - self.f_water, min=cfg["cell"]["min_land_share"])
        self.pumping_local = torch.clamp(torch.tensor(pump), min=0.0).to(device)  # mm/j de l'aire locale
        self.pumping = (self.pumping_local / land_share)  # mm/j de l'aire locale ramenés à la surface de terre, où vit la nappe ; les rares apports à la nappe (moins de 0,1 mm/j) sont ignorés
        self.is_lake = torch.tensor(g["is_lake"][nodes], device=device)
        self.net_w = torch.tensor(surf).to(device)  # m³/s nets au tronçon, positifs quand le tronçon reçoit
        self.n = nodes.size


def open_water_day(water, precip, etp, keep, is_lake):
    """Un jour d'eau libre hors lacs routés, en mm sur la surface d'eau libre : la pluie entre au réservoir, l'évaporation à l'ETP y est prise d'abord, le réservoir rend la part 1 − keep de son contenu, et le déficit d'évaporation est pris au débit du tronçon. Rend le nouveau stock et l'apport net au tronçon (négatif quand l'évaporation dépasse). Un lac routé garde le chemin direct, pluie moins ETP, son stock étant dans le routage."""
    avail = water + precip
    evap = torch.minimum(etp, avail)
    left = avail - evap
    release = left * (1.0 - keep)
    new = torch.where(is_lake, water, left - release)
    flow = torch.where(is_lake, precip - etp, release - (etp - evap))
    return new, flow


def simulate(model, b, start, stop, state=None, grad=True, keep_snow=None, all_nodes=False, log_rate_shift=0.0, start_sensitivity=None, grace_blocks=None):
    """Simule les jours [start, stop) du lot. Rend les débits (T, S) en m³/s aux stations, ou (T, N) à tous les tronçons du lot avec `all_nodes`, la neige aux tronçons demandés, l'état final, et les flux moyens par tronçon pour le contrôle. `log_rate_shift` : vitesse de vidange de la nappe multipliée par exp(log_rate_shift) (différence finie de la sensibilité). `start_sensitivity` (N, D) : sensibilité de l'état de départ de la cellule au logarithme de la vitesse de chaque tronçon ; l'état reçoit sensibilité × (θ − θ détaché), nul en valeur, par où le gradient atteint la vitesse à travers le stock hérité des fenêtres précédentes. `grace_blocks` (tronçons retenus, bloc de chacun, nombre de blocs, aire de chaque bloc) : rend en plus, en cinquième position, le stock journalier de chaque bloc (T, G), neige, cellules et nappe sur la fraction de terre, mm sur l'aire du bloc."""
    laws = model.cell.static_laws(b.static, model.reach_code(b.code_distance) if model.use_basin_codes else None)
    if log_rate_shift:
        laws.groundwater_rate = laws.groundwater_rate * math.exp(log_rate_shift)
    gates = None if model.cell.config.gru_reads_stores else model.cell.gate_terms(b.inputs[:stop], laws.latent)  # la GRU qui lit les stocks avance dans la boucle des jours
    dev = b.inputs.device
    if state is None:
        stores = model.cell.initial_state(b.n, device=dev)
        q_prev = torch.zeros(b.n, device=dev)
        lake_s = torch.zeros(b.router.lake_idx.numel(), device=dev)
    else:
        stores, q_prev, lake_s, water = state
    if state is None:
        water = torch.zeros(b.n, device=dev)
    if start_sensitivity is not None:
        theta = torch.log(laws.groundwater_rate)
        stores = stores + start_sensitivity * (theta - theta.detach())[:, None].to(stores.dtype)
    land = 1.0 - b.f_water
    to_m3s = b.area_km2 / 86.4
    keep = torch.exp(-1.0 / model.open_water_residence_days()) if model.open_water_store else None
    op = b.router.operator(model.celerity_factor(laws.latent)) if model.learn_celerity else None

    def run(stores, q_prev, lake_s, water, lo, hi):
        out, stores = model.cell.run(stores, b.precip[lo:hi], b.temp[lo:hi], b.etp[lo:hi], None if gates is None else gates[lo:hi], laws, b.pumping[lo:hi], keep_states=keep_snow is not None or grace_blocks is not None, forcing=b.inputs[lo:hi])
        if keep is None:
            open_water = b.precip[lo:hi] - b.etp[lo:hi]  # la pluie sur l'eau libre va à la rivière le jour même
        else:
            # eau libre hors lacs routés : réservoir linéaire journalier, évaporation à l'ETP prise d'abord au réservoir, le déficit pris au débit du tronçon (un étang évapore aussi par temps sec) ; les lacs routés gardent le chemin direct, leur stock est dans le routage
            rows = []
            for d in range(hi - lo):
                water, flow = open_water_day(water, b.precip[lo + d], b.etp[lo + d], keep, b.is_lake)
                rows.append(flow)
            open_water = torch.stack(rows)
        runoff = land * (out["q_fast"] + out["q_interflow"] + out["q_base"]) + b.f_water * open_water
        q_lat = torch.where(b.is_lake, runoff, torch.clamp(runoff, min=0.0)) * to_m3s  # un lac routé peut perdre par évaporation ; son stock est borné à zéro
        net_w = b.net_w[lo:hi]
        if model.pumping_deficit_from_river:  # le pompage que la nappe locale ne fournit pas est pris à la rivière du tronçon, comme une recharge induite par le puits
            net_w = net_w - (b.pumping_local[lo:hi] - land * out["pumping_taken"]) * to_m3s  # demande locale moins ce que la nappe a fourni ; compte aussi la part que le plancher de la surface de terre (lacs routés) ne transmet pas à la nappe
        qs = []
        for d in range(hi - lo):
            q_prev, lake_s = b.router.step(q_lat[d], q_prev, net_w[d], lake_s, op)
            qs.append(q_prev if all_nodes else q_prev[b.station_node])
        snow = out["storage"][:, keep_snow, SNOW] if keep_snow is not None else torch.zeros(hi - lo, 0, device=dev)
        flux = torch.stack([out[k].mean(0) for k in ("q_fast", "q_interflow", "q_base", "etr", "pumping_taken")], 0)
        if grace_blocks is None:
            blk = torch.zeros(hi - lo, 0, device=dev)
        else:
            sel, idx, n_blocks, block_area = grace_blocks
            total = out["storage"][:, sel, :GROUNDWATER + 1].sum(-1) * (land * b.area_km2)[sel]  # mm fois km² ; la variante à cellules de masse porte zéro au rang du versant
            blk = torch.zeros(hi - lo, n_blocks, dtype=total.dtype, device=dev).index_add_(1, idx, total) / block_area
        return stores, q_prev, lake_s, water, torch.stack(qs), snow, flux, blk

    q_all, snow_all, flux_all, blk_all = [], [], [], []
    chunk = model.cell.config.gate_chunk_days  # même découpage que la GRU : un point de contrôle par bloc
    for lo in range(start, stop, chunk):
        hi = min(lo + chunk, stop)
        if grad and torch.is_grad_enabled():
            stores, q_prev, lake_s, water, q, s, fl, bl = checkpoint(run, stores, q_prev, lake_s, water, lo, hi, use_reentrant=False)
        else:
            stores, q_prev, lake_s, water, q, s, fl, bl = run(stores, q_prev, lake_s, water, lo, hi)
        blk_all.append(bl)
        q_all.append(q)
        snow_all.append(s)
        flux_all.append(fl * (hi - lo))
    flux = torch.stack(flux_all).sum(0) / (stop - start)
    if grace_blocks is not None:
        return torch.cat(q_all), torch.cat(snow_all), (stores, q_prev, lake_s, water), flux, torch.cat(blk_all)
    return torch.cat(q_all), torch.cat(snow_all), (stores, q_prev, lake_s, water), flux


def storms_in(st, lo, hi):
    """Épisodes d'orage dont la fenêtre de huit jours (veille comprise) tient dans les jours [lo, hi) de la série d'entraînement, jours renumérotés depuis lo."""
    keep = (st["t"] - 1 >= lo) & (st["t"] + 7 <= hi)
    out = dict(st)
    for k in ("station", "pw", "co", "pool"):
        out[k] = st[k][keep]
    out["t"] = st["t"][keep] - lo
    return out


def spinup(model, b, spin_days, passes):
    with torch.no_grad():
        state = None
        for _ in range(passes):
            _, _, state, _ = simulate(model, b, 0, spin_days, state=state, grad=False)
    return tuple(s.detach() for s in state)


def spinup_sensitivity(model, b, spin_days, passes, step):
    """Mise en régime, et sensibilité de l'état de la cellule au logarithme de la vitesse de vidange de la nappe de chaque tronçon, par différence finie de pas `step` (même mise en régime, vitesse multipliée par exp(step)). Les tronçons n'échangent rien dans la cellule : une seule passe déplacée donne la sensibilité de chaque tronçon à sa propre vitesse."""
    with torch.no_grad():
        state = shifted = None
        for _ in range(passes):
            _, _, state, _ = simulate(model, b, 0, spin_days, state=state, grad=False)
            _, _, shifted, _ = simulate(model, b, 0, spin_days, state=shifted, grad=False, log_rate_shift=step)
    return tuple(s.detach() for s in state), (shifted[0] - state[0]) / step


def advance_sensitivity(model, b, start, stop, state, end_state, sensitivity, step):
    """Sensibilité de l'état de la cellule à la fin des jours [start, stop), par différence finie : mêmes jours depuis l'état de départ déplacé de `step` fois la sensibilité de départ, vitesse multipliée par exp(step), comparés à `end_state`. Seul l'état de la cellule est transporté : la sensibilité du débit routé (`q_prev`) et du stock des lacs routés (`lake_s`), seule voie par laquelle la vitesse d'un tronçon d'amont agit sur un autre tronçon, est abandonnée à chaque coupure ; approximation qui peut peser en aval d'un grand lac."""
    with torch.no_grad():
        shifted = (state[0] + step * sensitivity,) + tuple(state[1:])
        _, _, shifted, _ = simulate(model, b, start, stop, state=shifted, grad=False, log_rate_shift=step)
    return (shifted[0] - end_state[0]) / step


# ── Cibles auxiliaires ───────────────────────────────────────────────────────

def basin_precip(D):
    """Pluie moyenne de bassin de chaque station, pondérée par l'aire locale des tronçons en amont, (T, S) en mm/j."""
    g = D["g"]
    sets = upstream_sets(g["edge_index"], D["st"]["station_idx"], g["topo_order"].shape[0])
    local = {int(n_): i for i, n_ in enumerate(D["nodes"])}
    p = D["forcing"][..., D["forcing_names"].index("P")]
    out = np.zeros((p.shape[0], len(sets)), np.float64)
    for k, s in enumerate(sets):
        idx = np.array([local[int(n_)] for n_ in s])
        w = g["area_km2_local"][s]
        out[:, k] = (p[:, idx] * w).sum(1) / w.sum()
    return out


def recession_masks(q_mm, p, months, rc):
    """Jours secs d'été (pluie de bassin sous le seuil la veille, le jour et le lendemain, mois déclarés) ; par station, quantiles bas et hauts des débits observés valides."""
    T, S = q_mm.shape
    dry = np.zeros((T, S), bool)
    summer = np.isin(months, rc["months"])
    wet = rc["dry_precip_mm"]
    dry[1:-1] = (p[:-2] < wet) & (p[1:-1] < wet) & (p[2:] < wet) & summer[1:-1, None]
    x = np.full_like(q_mm, np.nan)
    y = np.full_like(q_mm, np.nan)
    x[1:-1], y[1:-1] = q_mm[1:-1], (q_mm[:-2] - q_mm[2:]) / 2.0
    valid = dry & np.isfinite(x) & np.isfinite(y) & (x > 0)
    low, high = np.zeros_like(valid), np.zeros_like(valid)
    tau = np.full((2, S), np.nan)
    for k in range(S):
        v = valid[:, k]
        if v.sum() < rc["min_days"]:
            continue
        lo, hi = np.quantile(x[v, k], [rc["low_quantile"], rc["high_quantile"]])
        low[:, k], high[:, k] = v & (x[:, k] <= lo), v & (x[:, k] >= hi)
        yl, yh = y[low[:, k], k].mean(), y[high[:, k], k].mean()
        if yl > 0 and yh > 0:
            tau[0, k], tau[1, k] = x[low[:, k], k].mean() / yl, x[high[:, k], k].mean() / yh
    return low, high, tau


def recession_term(q_mm, low, high, tau_obs, fit, band=math.inf, carried=None, sums=None):
    """Temps de vidange simulés contre observés, bas et hauts débits. Rend le terme de perte (écart absolu moyen des logarithmes par station), les rapports médians, et la part de l'écart qui sort de la plage admise : pour chaque famille, logarithme du rapport des moyennes géométriques au-delà de `band` (logarithme de la plage). `carried` : sommes (2 familles, stations) du débit et de sa baisse sur les autres fenêtres de la série, sans gradient, ajoutées à celles de la fenêtre pour que le temps de vidange soit celui de toute la période et non d'un seul été ; `sums` : liste où déposer les sommes de la fenêtre."""
    x = torch.zeros_like(q_mm)
    y = torch.zeros_like(q_mm)
    x[1:-1], y[1:-1] = q_mm[1:-1], (q_mm[:-2] - q_mm[2:]) / 2.0
    out, ratios, outside = [], [], []
    for j, mask in enumerate((low, high)):
        m = mask.to(q_mm.dtype)
        sx_all, sy_all = (x * m).sum(0), (y * m).sum(0)
        if sums is not None:
            sums.append(torch.stack([sx_all.detach(), sy_all.detach()]))
        if carried is not None:
            sx_all, sy_all = sx_all + carried[j, 0], sy_all + carried[j, 1]
        ok = fit & torch.isfinite(tau_obs[j])
        if not bool(ok.any()):
            out.append(q_mm.new_tensor(0.0))
            ratios.append(float("nan"))
            outside.append(q_mm.new_tensor(0.0))
            continue
        sx = torch.clamp(sx_all[ok], min=1e-9)
        tau = sx / torch.clamp(sy_all[ok], min=1e-3 * sx)
        gap = torch.log(tau) - torch.log(tau_obs[j][ok])
        out.append(gap.abs().mean())
        ratios.append(float(torch.exp(gap.detach().median())))
        outside.append(torch.clamp(gap.mean().abs() - band, min=0.0))
    return out[0] + out[1], ratios, outside[0] + outside[1]


def neisim_targets(cfg, D):
    """Équivalent en eau de la neige de NEISIM aux tronçons du domaine simulé, (T, n) en mm, et leurs indices globaux."""
    g = D["g"]
    index = {(t, int(i)): k for k, (t, i) in enumerate(zip(g["territory"], g["local_index"]))}
    nodes_set = {int(n_): i for i, n_ in enumerate(D["nodes"])}
    cols, glob = [], []
    for terr in np.unique(g["territory"]):
        path = Path(cfg["data"]["auxiliary"]) / f"neisim-{terr}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        values = z["valeurs"]  # une lecture : chaque accès à une clé du npz relit tout le tableau
        assert np.array_equal(z["times"][:D["end"]].astype("datetime64[D]"), D["dates"][:D["end"]].astype("datetime64[D]")), terr
        for j, li in enumerate(z["node_idx"]):
            k = index.get((terr, int(li)))
            if k is not None and k in nodes_set:
                cols.append(values[:D["end"], j])
                glob.append(k)
    return np.stack(cols, 1).astype(np.float32), np.array(glob)


def grace_targets(cfg, D):
    """Gravimétrie GRACE (mascons, `[data] grace`) pour le terme de forme : moyenne mensuelle de la case de chaque tronçon du graphe, mm ; mois GRACE de chaque jour de la série (-1 sans solution) ; bloc de comparaison de chaque tronçon, case de `[loss] grace_block_deg` degrés."""
    import xarray as xr
    g = D["g"]
    lat, lon = np.asarray(g["lat"], float), np.mod(np.asarray(g["lon"], float), 360.0)
    ds = xr.open_dataset(cfg["data"]["grace"], decode_times=False)
    glat, glon = ds["lat"].values, ds["lon"].values
    li = np.abs(glat[None, :] - lat[:, None]).argmin(1)
    lo = np.abs(glon[None, :] - lon[:, None]).argmin(1)
    cell_key = li * glon.size + lo
    cells, cell_of_node = np.unique(cell_key, return_inverse=True)
    values = ds["lwe_thickness"].isel(lat=xr.DataArray(cells // glon.size, dims="c"), lon=xr.DataArray(cells % glon.size, dims="c")).values * 10.0  # cm en mm
    month = (np.datetime64("2002-01-01") + ds["time"].values.astype(int).astype("timedelta64[D]")).astype("datetime64[M]")
    months = np.unique(month)
    series = np.stack([values[month == m_].mean(0) for m_ in months])  # deux solutions dans un même mois : leur moyenne
    day_month = np.searchsorted(months, np.asarray(D["dates"]).astype("datetime64[M]"))
    day_month = np.where((day_month < months.size) & (months[np.clip(day_month, 0, months.size - 1)] == np.asarray(D["dates"]).astype("datetime64[M]")), day_month, -1)
    deg = cfg["loss"]["grace_block_deg"]
    block_key = np.floor(lat / deg).astype(np.int64) * 100000 + np.floor(lon / deg).astype(np.int64)
    return dict(series=series.astype(np.float32), cell_of_node=cell_of_node, day_month=day_month, block_key=block_key)


def grace_term(blk, grace, obs_blocks, a_, z_, w):
    """Écart de forme du stock du modèle à GRACE sur une fenêtre : par bloc, moyennes mensuelles du stock simulé et de GRACE sur les mêmes tronçons, chaque côté centré et réduit sur les mois de la fenêtre, puis écart absolu moyen. `blk` (T, G) stock simulé du bloc en mm ; `obs_blocks` (mois GRACE, G) GRACE du bloc. Rend le terme et le nombre de blocs."""
    dm = grace["day_month"][a_:z_]
    ids, counts = np.unique(dm[dm >= 0], return_counts=True)
    ids = ids[counts >= w["grace_min_days"]]
    if ids.size < w["grace_min_months"] or blk.shape[1] == 0:
        return blk.new_tensor(0.0), 0
    avg = torch.tensor((dm[None, :] == ids[:, None]).astype(np.float32), device=blk.device)
    avg = avg / avg.sum(1, keepdim=True)
    sim = avg @ blk  # (mois, G)
    obs = obs_blocks[torch.as_tensor(ids, device=blk.device)]
    floor = w["grace_std_floor_mm"]
    z_sim = (sim - sim.mean(0)) / torch.clamp(sim.std(0), min=floor)
    z_obs = (obs - obs.mean(0)) / torch.clamp(obs.std(0), min=floor)
    return (z_sim - z_obs).abs().mean(), blk.shape[1]


TERM_WEIGHT = {"debit": "w_flow", "vidange": "w_recession", "orages": "w_storms", "neige": "w_snow", "plage": "w_band", "regime": "w_regime", "grace": "w_grace"}  # poids de la recette de chaque terme de la perte


# ── Entraînement ─────────────────────────────────────────────────────────────

def make_batches(D, max_nodes, rng, train_only=False):
    """Lots de groupes entiers ; à l'entraînement, seuls les groupes qui portent une station d'entraînement sont simulés."""
    order = rng.permutation(len(D["groups"]))
    if train_only:
        order = [gi for gi in order if any(not D["held"][i] for i in D["groups"][gi][0])]
    batches, cur, size = [], [], 0
    for gi in order:
        n_ = D["groups"][gi][1].size
        if cur and size + n_ > max_nodes:
            batches.append(cur)
            cur, size = [], 0
        cur.append(int(gi))
        size += n_
    if cur:
        batches.append(cur)
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--fold", default="all")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=None)  # test de coût : arrêt après ce nombre de lots
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-root", default="")  # dossier d'export_upstream.py, qui remplace les chemins de [data]
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-initial-validation", action="store_true")  # test de coût : pas de validation du modèle de départ
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("training", {}).get("term_gradient_probe", False):  # la sonde rétropropage plusieurs fois le même graphe : la compilation ne doit pas réutiliser ses tampons
        from torch._functorch import config as functorch_config  # nom propre : un « import torch... » ici rendrait torch local à main
        functorch_config.donated_buffer = False
    if args.data_root:  # jeu réduit copié sur une autre machine : tout est sous ce dossier
        r_ = Path(args.data_root)
        cfg["data"].update(root=str(r_), auxiliary=str(r_ / "auxiliaires"), recession_targets=str(r_ / "cibles-rivieres.csv"), bench_folds=str(r_ / "bench-folds"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out / "config.toml")  # la configuration voyage avec les poids : un modèle ne se rejoue qu'avec elle
    torch.manual_seed(cfg["training"]["seed"])
    rng = np.random.default_rng(cfg["training"]["seed"])
    targets = Path(cfg["data"]["recession_targets"])
    b_med = float(pl.read_csv(targets if targets.is_absolute() else REPO.parents[1] / "meandre" / targets)["b"].median())
    cfg["_groundwater_exponent"] = 1.0 / (2.0 - b_med)
    log(f"exposant de récession médian b = {b_med:.3f}, exposant de la nappe n = {cfg['_groundwater_exponent']:.3f}")
    D = load(cfg, args.fold)
    D["static_raw"] = np.load(Path(cfg["data"]["root"]) / "static.npy")
    D["static_raw_names"] = [d["name"] for d in __import__("json").loads((Path(cfg["data"]["root"]) / "static_names.json").read_text(encoding="utf-8"))]
    D["withdrawals"] = dict(np.load(Path(cfg["data"]["root"]) / "withdrawals.npz"))
    dates = D["days"]
    p = cfg["period"]
    i_train = int(np.searchsorted(D["dates"], np.datetime64(p["train_start"])))
    i_train_end = int(np.searchsorted(D["dates"], np.datetime64(p["train_end"]), side="right"))
    i_score = int(np.searchsorted(D["dates"], np.datetime64(p["score_start"])))
    i_val = int(np.searchsorted(D["dates"], np.datetime64(p["val_start"])))
    end = D["end"]
    # Normalisation des entrées sur la période d'entraînement
    raw = np.concatenate([D["forcing"][i_train:i_train_end:7], D["etp"][i_train:i_train_end:7, :, None]], -1)
    norm = (torch.tensor(raw.reshape(-1, raw.shape[-1]).mean(0), dtype=torch.float32), torch.tensor(raw.reshape(-1, raw.shape[-1]).std(0) + 1e-6, dtype=torch.float32))
    del raw
    # Débits et cibles auxiliaires
    st = D["st"]
    q_obs = st["q_obs"][:end].astype(np.float64)
    area_phys = D["g"]["area_km2_physical"][st["station_idx"]]
    to_m3s = area_phys / 86.4
    q_mm = q_obs / to_m3s
    p_basin = basin_precip(D)
    months = dates[:end].month.to_numpy()
    tr = slice(i_train, i_train_end)
    low, high, tau = recession_masks(q_mm[tr], p_basin[tr], months[tr], cfg["recession"])
    log(f"temps de vidange observés (médianes) : bas débits {np.nanmedian(tau[0]):.1f} j, hauts débits {np.nanmedian(tau[1]):.1f} j, {int(np.isfinite(tau[0]).sum())} stations")
    storms = storm_targets({"dates": D["dates"][:end], "apport": p_basin, "q_obs": q_obs}, np.arange(i_train, i_train_end), to_m3s, D["ids"])
    snow_obs, snow_nodes = neisim_targets(cfg, D)
    log(f"NEISIM : {snow_nodes.size} tronçons du domaine simulé")
    w = cfg["loss"]
    log_band = math.log(w["band"])
    grace = grace_targets(cfg, D) if w.get("w_grace", 0.0) > 0.0 else None  # terme de forme sur GRACE ; absent des configurations antérieures
    if grace is not None:
        log(f"GRACE : {grace['series'].shape[0]} mois, {grace['series'].shape[1]} cases, blocs de {w['grace_block_deg']} degrés")
    thresholds = []
    for s in range(len(D["ids"])):
        qq = q_obs[i_train:i_train_end, s]
        qq = qq[np.isfinite(qq)]
        thresholds.append(float(np.quantile(qq, w["peak_quantile"])) if qq.size > w["min_valid_days"] else float("inf"))
    thresholds = torch.tensor(thresholds, dtype=torch.float64)
    fit_all = torch.tensor(~D["held"]) & torch.isfinite(thresholds)
    doy = torch.tensor(dates[:end].dayofyear.to_numpy())
    winter = torch.tensor(np.isin(months, w["snow_months"]))
    dev = torch.device(args.device)
    model = GraphModel(cfg, n_forcing=len(D["forcing_names"]) + 1 + 2, n_static=D["static"].shape[1]).to(dev)
    if args.resume:
        saved = torch.load(args.resume, map_location=dev)
        if model.cell.config.gru_reads_stores and "cell.recurrent.weight_ih_l0" in saved:  # départ depuis une GRU qui ne lisait pas les stocks : mêmes poids, colonnes des niveaux des stocks à zéro
            for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                weight = saved.pop(f"cell.recurrent.{k}_l0")
                if k == "weight_ih":
                    weight = torch.cat([weight, torch.zeros(weight.shape[0], 4, dtype=weight.dtype, device=weight.device)], dim=1)
                saved[f"cell.recurrent_cell.{k}"] = weight
        res = model.load_state_dict(saved, strict=False)
        assert not res.unexpected_keys and set(res.missing_keys) <= {"log_open_water", "cell.rate_extra_head.weight", "cell.rate_extra_head.bias"}, res  # peuvent manquer : le temps de séjour de l'eau libre, repris à sa valeur de départ, et la tête de l'extension du taux de la nappe, nulle au départ
        log("reprise :", res)
    if model.use_basin_codes:
        model.code_active.copy_(fit_all.to(model.code_active.device))
        log(f"champ par noyau : {int(fit_all.sum())} bassins à vecteur appris, portée de départ {cfg['cell']['kernel_length_km']} km")
    code_params = [model.basin_codes, model.log_kernel_length] if model.use_basin_codes else []
    other_params = [p_ for p_ in model.parameters() if all(p_ is not q_ for q_ in code_params)]
    lr_factors = [1.0, cfg["training"]["code_lr_factor"]] if code_params else [1.0]  # les vecteurs des bassins ne reçoivent de gradient que des fenêtres de leur lot : un taux propre plus fort
    opt = torch.optim.Adam([{"params": other_params}] + ([{"params": code_params}] if code_params else []), lr=cfg["training"]["lr"])
    epochs = args.epochs if args.epochs is not None else cfg["training"]["epochs"]
    lr_final = cfg["training"].get("lr_final", cfg["training"]["lr"])  # taux de la dernière époque ; décroissance en cosinus d'une époque à l'autre, constante si la clé est absente
    carry_recession = cfg["recession"].get("carry_windows", False)  # temps de vidange jugé sur toute la série : les sommes des autres fenêtres, du passage précédent, s'ajoutent sans gradient à celles de la fenêtre
    recession_memory = {}
    spin_days = i_train
    window_days = cfg["training"]["window_days"]
    sensitivity_step = cfg["training"].get("rate_sensitivity_step", 0.0)  # > 0 : sensibilité de l'état de la cellule à la vitesse de la nappe transportée d'une fenêtre à la suivante (différence finie de ce pas en logarithme) ; 0 : état coupé entre fenêtres, le gradient ne voit pas l'effet de la vitesse sur le stock hérité
    q_obs_t = torch.tensor(q_obs)
    lowt, hight, taut = torch.tensor(low), torch.tensor(high), torch.tensor(tau)
    batch_cache = {}
    history = []
    n_batches_done = 0
    code_dropout = cfg["training"]["code_dropout"]
    code_rng = torch.Generator().manual_seed(int(cfg["training"]["seed"]))
    train_batches = make_batches(D, cfg["training"]["max_batch_nodes"], rng, train_only=True)  # lots fixes, ordre tiré à chaque époque : un graphe compilé par lot
    for epoch in range(epochs + 1):
        if epoch > 0:
            model.train()
            lr_now = lr_final + 0.5 * (cfg["training"]["lr"] - lr_final) * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1)))
            for group, factor in zip(opt.param_groups, lr_factors):
                group["lr"] = lr_now * factor
            log(f"époque {epoch} : taux d'apprentissage {lr_now:.3g}")
            for bi, bk in enumerate(rng.permutation(len(train_batches))):
                group_ids = train_batches[bk]
                t0 = time.time()
                key = tuple(sorted(group_ids))
                b = Batch(cfg, D, group_ids, dev, norm)
                if model.use_basin_codes and code_dropout > 0:  # abandon des vecteurs : une part des bassins jaugés passe le lot sans son vecteur, les lois des attributs doivent tenir seules là où aucun bassin n'est jaugé
                    model.code_keep = torch.rand(len(model.code_active), generator=code_rng).to(dev) >= code_dropout
                snow_sel = np.flatnonzero(np.isin(b.global_nodes, snow_nodes))
                snow_cols = np.searchsorted(snow_nodes, b.global_nodes[snow_sel]) if snow_sel.size else np.array([], int)
                grace_blocks = None
                if grace is not None:  # blocs du lot : tronçons du lot dans chaque case de grace_block_deg degrés, blocs trop petits écartés ; GRACE du bloc pondéré par l'aire comme le stock simulé
                    area_np = b.area_km2.double().cpu().numpy()
                    keys, inverse = np.unique(grace["block_key"][b.global_nodes], return_inverse=True)
                    block_area = np.bincount(inverse, weights=area_np)
                    big = block_area >= w["grace_min_block_km2"]
                    sel_np = np.flatnonzero(big[inverse])
                    renum = np.cumsum(big) - 1
                    idx_np = renum[inverse[sel_np]]
                    obs_cells = grace["series"][:, grace["cell_of_node"][b.global_nodes[sel_np]]]
                    obs_np = np.zeros((obs_cells.shape[0], int(big.sum())))
                    np.add.at(obs_np.T, idx_np, (obs_cells * area_np[sel_np][None, :]).T)
                    obs_blocks = torch.tensor(obs_np / block_area[big][None, :], dtype=torch.float32, device=dev)
                    grace_blocks = (torch.tensor(sel_np, device=dev), torch.tensor(idx_np, device=dev), int(big.sum()), torch.tensor(block_area[big], dtype=torch.float32, device=dev))
                if sensitivity_step > 0:
                    state, sensitivity = spinup_sensitivity(model, b, spin_days, p["spinup_passes"], sensitivity_step)
                else:
                    state, sensitivity = spinup(model, b, spin_days, p["spinup_passes"]), None
                if window_days > 0:  # fenêtres successives, un pas d'optimisation par fenêtre, état transmis sans gradient ; 2001 et 2002 servent de mise en régime
                    with torch.no_grad():
                        start_state = state
                        _, _, state, _ = simulate(model, b, i_train, i_score, state=state, grad=False)
                        if sensitivity is not None:
                            sensitivity = advance_sensitivity(model, b, i_train, i_score, start_state, state, sensitivity, sensitivity_step)
                    starts = list(range(i_score, i_train_end, window_days))
                    if len(starts) > 1 and i_train_end - starts[-1] < window_days // 2:
                        starts.pop()  # un reste de moins d'une demi-fenêtre rejoint la fenêtre précédente : la perte a besoin d'un été
                    spans = list(zip(starts, starts[1:] + [i_train_end]))
                else:
                    spans = [(i_train, i_train_end)]
                for si, (a_, z_) in enumerate(spans):
                    state = tuple(s_.detach() for s_ in state)
                    start_state = state
                    sim_out = simulate(model, b, a_, z_, state=state, keep_snow=torch.tensor(snow_sel, device=dev) if snow_sel.size else None, start_sensitivity=sensitivity, grace_blocks=grace_blocks)
                    q_sim, snow, state, flux = sim_out[:4]
                    if sensitivity is not None:  # avant le pas d'optimisation : la sensibilité suit les poids qui ont produit l'état de fin
                        sensitivity = advance_sensitivity(model, b, a_, z_, start_state, tuple(s_.detach() for s_ in state), sensitivity, sensitivity_step)
                    q_sim = q_sim.double().cpu()
                    stations = b.stations
                    fit = fit_all[stations]
                    terms = {}
                    s0 = max(i_score, a_)
                    if bool(fit.any()):
                        terms["debit"] = training_loss(q_obs_t[s0:z_][:, stations][:, fit], q_sim[s0 - a_:][:, fit], doy[s0:z_], thresholds[stations][fit])
                        sim_mm = q_sim / torch.tensor(to_m3s[stations])
                        memory = recession_memory.get(key) if carry_recession else None
                        carried = None
                        if memory is not None and len(memory) == len(spans):
                            carried = sum(m_ for k_, m_ in memory.items() if k_ != si)
                        window_sums = []
                        terms["vidange"], tau_ratio, terms["plage"] = recession_term(sim_mm, lowt[a_ - i_train:z_ - i_train, stations], hight[a_ - i_train:z_ - i_train, stations], taut[:, stations], fit, band=log_band, carried=carried, sums=window_sums)
                        if carry_recession:
                            recession_memory.setdefault(key, {})[si] = torch.stack(window_sums)
                        full = torch.zeros(z_ - a_, len(D["ids"]), dtype=torch.float64)
                        full[:, stations] = sim_mm
                        fit_full = torch.zeros(len(D["ids"]), dtype=torch.bool)
                        fit_full[stations] = fit
                        st_terms = storm_term(full, storms_in(storms, a_ - i_train, z_ - i_train), fit_full, band=log_band)
                        terms["orages"] = st_terms["sig_orages"] if torch.isfinite(st_terms["sig_orages"]) else q_sim.new_tensor(0.0)
                        if w.get("w_regime", 0.0) > 0.0:  # régime mensuel : écart absolu du logarithme du volume simulé sur observé de chaque mois de la fenêtre, jours mesurés ; absent des configurations antérieures
                            qo_r = q_obs_t[s0:z_][:, stations][:, fit]
                            qs_r = q_sim[s0 - a_:][:, fit]
                            mo_r = torch.tensor(months[s0:z_])
                            gaps = []
                            for m_ in torch.unique(mo_r):
                                sel = mo_r == m_
                                ok_r = torch.isfinite(qo_r[sel])
                                so_r = torch.where(ok_r, qo_r[sel], 0.0).sum(0)
                                ss_r = torch.where(ok_r, qs_r[sel], 0.0).sum(0)
                                use_r = (ok_r.sum(0) >= w["regime_min_days"]) & (so_r > 0)
                                gaps.append((torch.log(torch.clamp(ss_r[use_r], min=1e-9)) - torch.log(so_r[use_r])).abs())
                            gaps = torch.cat(gaps)
                            terms["regime"] = gaps.mean() if gaps.numel() else q_sim.new_tensor(0.0)
                        if torch.isfinite(st_terms["orages_hors_bande"]):
                            terms["plage"] = terms["plage"] + st_terms["orages_hors_bande"]  # cases régionales des orages (classe de pluie et humidité préalable) hors de la plage admise
                    else:
                        tau_ratio = [float("nan")] * 2
                        st_terms = {}
                    if snow_sel.size:
                        obs = torch.tensor(snow_obs[a_:z_][:, snow_cols], device=dev)
                        ok = torch.isfinite(obs) & winter[a_:z_].to(dev)[:, None]
                        terms["neige"] = torch.where(ok, (snow - torch.nan_to_num(obs)).abs(), 0.0).sum() / torch.clamp(torch.where(ok, obs, 0.0).sum(), min=1.0)
                    if grace is not None:
                        terms["grace"], n_grace_blocks = grace_term(sim_out[4], grace, obs_blocks, a_, z_, w)
                    loss = sum(w[TERM_WEIGHT[k]] * v.to(dev) for k, v in terms.items())
                    probe = {}
                    probing = cfg["training"].get("term_gradient_probe", False)
                    if probing:  # sonde : gradient de chaque terme pondéré, norme et cosinus avec celui du débit, sans pas d'optimisation ; absent des configurations antérieures
                        params = [p_ for p_ in model.parameters() if p_.requires_grad]
                        vecs = {}
                        for k, v in terms.items():
                            wk = w[TERM_WEIGHT[k]]
                            if wk == 0.0 or not v.requires_grad:
                                continue
                            g_ = torch.autograd.grad(wk * v.to(dev), params, retain_graph=True, allow_unused=True)
                            vecs[k] = torch.cat([(gi if gi is not None else torch.zeros_like(pi)).flatten() for gi, pi in zip(g_, params)]).double()
                        total = sum(vecs.values())
                        names_ = list(vecs)
                        for i_, k in enumerate(names_):
                            g_ = vecs[k]
                            probe["gnorme_" + k] = float(g_.norm())
                            for other in names_[:i_]:  # chaque paire une fois, dans l'ordre des termes : cos_debit_<terme> comme avant
                                probe[f"cos_{other}_{k}"] = float(torch.dot(g_, vecs[other]) / (g_.norm() * vecs[other].norm() + 1e-30))
                            rest = total - g_
                            probe["cos_reste_" + k] = float(torch.dot(g_, rest) / (g_.norm() * rest.norm() + 1e-30))
                    opt.zero_grad()
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["clip_grad_norm"]))
                    if not math.isfinite(gnorm):
                        bad = [n_ for n_, p_ in model.named_parameters() if p_.grad is not None and not torch.isfinite(p_.grad).all()]
                        raise SystemExit(f"gradient non fini au lot {bi} de l'époque {epoch} : {bad}")
                    if not probing:
                        opt.step()
                    n_batches_done += 1
                    line = dict(epoch=epoch, batch=bi, debut=str(D["dates"][a_])[:10], nodes=b.n, stations=int(fit.sum()), perte=float(loss.detach()), **{k: float(v.detach()) for k, v in terms.items()}, vidange_bas_rapport=tau_ratio[0], vidange_haut_rapport=tau_ratio[1], norme_gradient=gnorm, secondes=time.time() - t0, memoire_go=torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0, etr_mm_an=float(flux[3].mean()) * 365.0, base_mm_an=float(flux[2].mean()) * 365.0)
                    if sensitivity is not None:  # taille de la sensibilité transportée, pour voir tôt si elle enfle d'une fenêtre à l'autre
                        mass = model.cell.config.mass_cells
                        ground, first_hidden = (1, 2 + mass) if mass > 0 else (3, 4)  # rang de la nappe et du premier état caché : [neige, nappe, cellules, caché] avec cellules de masse, [neige, racines, versant, nappe, caché] sans
                        line.update(sensibilite_nappe_max=float(sensitivity[:, ground].abs().max()), sensibilite_cache_max=float(sensitivity[:, first_hidden:].abs().max()) if sensitivity.shape[1] > first_hidden else 0.0)
                    line.update(probe)
                    if grace is not None:
                        line["grace_blocs"] = n_grace_blocks
                    for k_ in ("orages_rapport_c0", "orages_rapport_c1", "orages_rapport_c2", "orages_rapport_c3", "orages_rapport_sec", "orages_rapport_humide"):
                        if k_ in st_terms:
                            line[k_] = st_terms[k_]
                    history.append(line)
                    log(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in line.items()))
                    pd.DataFrame(history).to_csv(out / "journal.csv", index=False)
                del b
                if args.max_batches is not None and n_batches_done >= args.max_batches:
                    log("arrêt du test de coût")
                    return
        if epoch == 0 and args.no_initial_validation:
            continue
        # Validation 2019-2021 sur toutes les stations, sans gradient
        model.eval()
        if model.use_basin_codes:
            model.code_keep = None
        t0 = time.time()
        q_val = np.full((end, len(D["ids"])), np.nan)
        flux_rows = []
        with torch.no_grad():
            for group_ids in make_batches(D, cfg["training"]["max_batch_nodes"], np.random.default_rng(0)):
                b = Batch(cfg, D, group_ids, dev, norm)
                state = spinup(model, b, spin_days, p["spinup_passes"])
                q_sim, _, _, flux = simulate(model, b, i_train, end, state=state, grad=False)
                q_val[i_train:end, b.stations] = q_sim.cpu().numpy()
                flux_rows.append(flux.cpu().numpy() * b.n)
                del b
        tab = validation_table(torch.tensor(q_obs[i_val:end]), torch.tensor(q_val[i_val:end]), doy[i_val:end], thresholds, D["ids"])
        tab["ecartee"] = D["held"]
        ok = np.isfinite(tab.drop(columns="ecartee").sum(axis=1).to_numpy())
        held = ok & D["held"]
        seen = ok & ~D["held"]
        per_term = lambda m: tab.loc[m].drop(columns="ecartee").mean()
        summary = dict(epoch=epoch, perte_vues=float(per_term(seen).sum()), n_vues=int(seen.sum()), secondes_validation=time.time() - t0)
        if held.any():
            summary.update(perte_jamais_vues=float(per_term(held).sum()), n_jamais_vues=int(held.sum()), **{f"jv_{k}": float(v) for k, v in per_term(held).items()})
        log("VALIDATION " + " | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items()))
        tab.to_csv(out / f"validation-e{epoch:02d}.csv")
        np.savez_compressed(out / f"series-e{epoch:02d}.npz", q_sim=q_val.astype(np.float32), q_obs=q_obs.astype(np.float32), dates=D["dates"][:end], station_ids=np.array(D["ids"]))
        torch.save(model.state_dict(), out / f"modele-e{epoch:02d}.pt")
        pd.DataFrame([summary]).to_csv(out / "validations.csv", mode="a", header=not (out / "validations.csv").exists(), index=False)


if __name__ == "__main__":
    main()
