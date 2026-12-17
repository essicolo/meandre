"""Extraction du domaine québécois sur disque, pour un modèle de graphe autonome (GRU par tronçon, nappe explicite, routage de Muskingum).

Le domaine est chargé par le chargeur du pilote, `meandre.run.province_data.load_domain`, avec la recette et les réglages résolus comme le fait `meandre/run/pilot.py` (lignes 77 à 113 et 215 à 220 au 2026-12-09). Le modèle de graphe lit ensuite les fichiers écrits ici et ne touche plus à la machinerie du pilote.

    python experiments/graph-gru/extract_domain.py D:/meandre-data/graph-gru/quebec --region quebec

Le dossier de sortie reçoit forcing.npy, etp.npy, dates.npy, static.npy, graph.npz, stations.npz, withdrawals.npz, les deux fichiers de noms en JSON et un README.md écrit à partir des grandeurs calculées. Aucun entraînement, aucune simulation.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import psutil
import torch

from meandre.utils import paths as _paths
from meandre.utils import settings as _settings
from meandre.utils.recipe import apply_recipe
from meandre import observations as _obs
from meandre.training.loss import normalize_loss_section

# Unités des canaux telles que le code les documente : ETModule.penman_monteith (meandre/vertical/evapotranspiration.py) pour Tmin, Tmax, Rn, u2 et ea, build_forcing_region.py et fix_forcing_wind.py pour la construction.
CHANNEL_DOC = {
    "P": ("mm/j", "précipitation totale (pluie et neige), cumul des valeurs horaires CaSR 3.2 sur le jour local UTC-5"),
    "Tmin": ("degC", "température minimale de l'air à 1,5 m, sur le jour UTC"),
    "Tmax": ("degC", "température maximale de l'air à 1,5 m, sur le jour UTC"),
    "Rn": ("MJ/m2/j", "rayonnement net FAO-56 tiré des flux CaSR courte et grande longueur d'onde, albédo 0,23, borné à zéro"),
    "u2": ("m/s", "vent à 2 m, converti de noeuds en m/s puis de 10 m à 2 m"),
    "ea": ("kPa", "pression de vapeur effective, tirée du point de rosée à 1,5 m"),
}


def pilot_territories() -> list[str]:
    """Liste TERRITORIES du pilote, lue dans sa source sans l'exécuter (l'importer lancerait le pilote)."""
    tree = ast.parse((REPO_ROOT / "meandre" / "run" / "pilot.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TERRITORIES" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise RuntimeError("TERRITORIES introuvable dans meandre/run/pilot.py")


def configure_like_pilot(recipe_path: str) -> tuple[dict, dict, str | None, str | None]:
    """Reproduit la lecture de la recette par le pilote : section [recipe], observables déclarés, réglages, périodes, section [loss], tables du plafond."""
    cfg = tomllib.load(open(recipe_path, "rb"))
    set_values = apply_recipe(cfg.get("recipe") or cfg.get("recette"))
    cfg["loss"], cfg["training"], other_observations, obs_messages = _obs.translate(cfg.get("observations"), cfg.get("loss") or {}, cfg.get("training") or {})
    for section, values in other_observations.items():
        for key, value in values.items():
            if (cfg.get(section) or {}).get(key, value) != value:
                raise SystemExit(f"[observations] {section}.{key} declare deux fois avec deux valeurs")
            cfg.setdefault(section, {})[key] = value
    for message in obs_messages:
        print(f"[observations] {message}")
    file_settings = _settings.configure(cfg)
    print(f"[reglages] {len(file_settings)} reglage(s) du paquet pris dans le fichier : {', '.join(file_settings)}")
    period = cfg.get("period") or {}
    if "train_end" in period and "JOINT_SPLIT" not in os.environ:
        os.environ["JOINT_SPLIT"] = f"{period['train_end']},{period['val_start']},{period['val_end']}"
    if "eval_start" in period and "ETL_HELDOUT" not in os.environ:
        os.environ["ETL_HELDOUT"] = f"{period['eval_start']},{period['eval_end']}"
    if set_values:
        print(f"[recette] {len(set_values)} reglage(s) pose(s) depuis la section [recipe] : {', '.join(set_values)}")
    lcfg = normalize_loss_section(cfg["loss"])
    soil = cfg.get("soil") or {}
    ceiling_table = str((soil.get("ceiling_from_materials") or {}).get("table", "")).replace("{DERIVES}", _paths.DERIVED_ROOT) or None
    drainage_table = str((soil.get("ceiling_from_drainage") or {}).get("table", "")).replace("{DERIVES}", _paths.DERIVED_ROOT) or None
    return cfg, lcfg, drainage_table, ceiling_table


def memory_gb() -> tuple[float, float]:
    """(mémoire résidente, pointe de mémoire résidente) du processus, en Go."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return info.rss / 1e9, peak / 1e9


def stage(message: str, t0: float) -> None:
    rss, peak = memory_gb()
    print(f"[extraction] {message} | {time.time() - t0:.0f} s | memoire {rss:.1f} Go, pointe {peak:.1f} Go", flush=True)


def check_forcing_against_sources(host, parts_meta, times, forcing_variables) -> None:
    """Compare trois jours du forçage fusionné aux fichiers NetCDF des territoires : le cache disque de load_domain n'a pas d'empreinte, un fichier périmé passerait sans bruit."""
    import xarray as xr
    from meandre.adapters.physitel import forcing_path
    days = [0, len(times) // 2, len(times) - 1]
    for name, _node_ids, offset, size in parts_meta:
        ds = xr.open_dataset(forcing_path(name))
        source_times = ds["time"].values
        if len(source_times) < len(times) or not np.array_equal(source_times[:len(times)].astype("datetime64[D]"), np.asarray(times.values).astype("datetime64[D]")):
            raise ValueError(f"{name}: dates du NetCDF et du domaine differentes")
        for day in days:
            source = ds["forcing"].isel(time=day).values[:, :len(forcing_variables)]
            merged = np.asarray(host[day, offset:offset + size, :])
            if not np.array_equal(source.astype(np.float32), merged, equal_nan=True):
                raise ValueError(f"{name}: forcage fusionne different du NetCDF au jour {day} (cache disque du domaine perime ?)")
        ds.close()
    print(f"[extraction] forcage fusionne identique aux NetCDF des {len(parts_meta)} territoires sur les jours {days}")


def write_forcing_and_etp(host, out_dir: Path, forcing_variables: list[str], kc: float, block_days: int, t0: float) -> dict:
    """Copie le forçage par blocs de jours dans un memmap .npy et calcule l'ETP de Penman-Monteith du même bloc."""
    from meandre.vertical.evapotranspiration import ETModule
    n_days, n_nodes, n_channels = host.shape
    forcing_out = np.lib.format.open_memmap(out_dir / "forcing.npy", mode="w+", dtype=np.float32, shape=(n_days, n_nodes, n_channels))
    etp_out = np.lib.format.open_memmap(out_dir / "etp.npy", mode="w+", dtype=np.float32, shape=(n_days, n_nodes))
    et_module = ETModule("penman")
    index = {name: forcing_variables.index(name) for name in ("Tmin", "Tmax", "Rn", "u2", "ea")}
    nan_count = np.zeros(n_channels, dtype=np.int64)
    total = np.zeros(n_channels, dtype=np.float64)
    low = np.full(n_channels, np.inf)
    high = np.full(n_channels, -np.inf)
    etp_nan = 0
    etp_total = 0.0
    etp_high = -np.inf
    for start in range(0, n_days, block_days):
        stop = min(start + block_days, n_days)
        block = np.array(host[start:stop], dtype=np.float32)
        forcing_out[start:stop] = block
        nan_count += np.isnan(block).sum(axis=(0, 1))
        total += np.nansum(block, axis=(0, 1), dtype=np.float64)
        low = np.minimum(low, np.nanmin(block, axis=(0, 1)))
        high = np.maximum(high, np.nanmax(block, axis=(0, 1)))
        tensor = torch.from_numpy(block)
        with torch.no_grad():
            etp = et_module.penman_monteith(tensor[..., index["Tmin"]], tensor[..., index["Tmax"]], tensor[..., index["Rn"]], tensor[..., index["u2"]], tensor[..., index["ea"]]) * kc
        etp = etp.numpy().astype(np.float32)
        etp_out[start:stop] = etp
        etp_nan += int(np.isnan(etp).sum())
        etp_total += float(np.nansum(etp, dtype=np.float64))
        etp_high = max(etp_high, float(np.nanmax(etp)))
        if (start // block_days) % 5 == 0:
            stage(f"forcage et ETP ecrits jusqu'au jour {stop}/{n_days}", t0)
    forcing_out.flush()
    etp_out.flush()
    del forcing_out
    del etp_out
    n_values = n_days * n_nodes
    return {
        "nan": nan_count.tolist(),
        "mean": (total / np.maximum(n_values - nan_count, 1)).tolist(),
        "min": low.tolist(),
        "max": high.tolist(),
        "etp_nan": etp_nan,
        "etp_mean": etp_total / max(n_values - etp_nan, 1),
        "etp_max": etp_high,
    }


def reconstructed_mask(q_obs: np.ndarray, station_ids: list[str], times) -> np.ndarray:
    """Masque (T, G) des débits reconstitués (indicateur `reconstructed` de la table observations de chaque base DuckDB)."""
    import duckdb
    from meandre.adapters.physitel import database_path
    mask = np.zeros(q_obs.shape, dtype=bool)
    columns_of = {}
    for j, sid in enumerate(station_ids):
        columns_of.setdefault(sid, []).append(j)
    territories = sorted({sid.split(":", 1)[0] for sid in station_ids})
    day_index = {d: i for i, d in enumerate(np.asarray(times.values).astype("datetime64[D]"))}
    for name in territories:
        con = duckdb.connect(database_path(name), read_only=True)
        rows = con.execute("select station_id, date from observations where reconstructed").fetchall()
        con.close()
        for sid, day in rows:
            i = day_index.get(np.datetime64(day, "D"))
            if i is None:
                continue
            for j in columns_of.get(f"{name}:{sid}", []):
                mask[i, j] = True
    return mask & np.isfinite(q_obs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrait le domaine du pilote sur disque pour un modele de graphe autonome.")
    parser.add_argument("output", help="dossier de sortie, par exemple $MEANDRE_DATA/graph-gru/quebec")
    parser.add_argument("--recipe", default=".runs/quebec/recipe.toml", help="recette TOML du modele")
    parser.add_argument("--region", default="quebec", help="quebec (les territoires du pilote) ou liste separee par des virgules")
    parser.add_argument("--block-days", type=int, default=365, help="jours copies par bloc pour borner la memoire")
    args = parser.parse_args()
    t0 = time.time()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    territories = pilot_territories()
    names = territories if args.region.lower() == "quebec" else [x.strip().lower() for x in args.region.split(",") if x.strip()]
    cfg, lcfg, drainage_table, ceiling_table = configure_like_pilot(args.recipe)
    kc = float((cfg.get("literature_prior") or {})["K_c"])

    from meandre.adapters.physitel import FORCING_VARIABLES
    from meandre.run.province_data import load_domain
    stage(f"chargement de {len(names)} territoire(s) : {', '.join(names)}", t0)
    r = load_domain(names, lcfg, device="cpu", schema_names=territories, drainage_table=drainage_table, ceiling_table=ceiling_table)
    stage("domaine charge", t0)

    td = r["train_data"]
    vd = r["val_data"]
    times = r["times"]
    host = td.forcing._host
    n_days, n_nodes, n_channels = host.shape
    forcing_variables = list(FORCING_VARIABLES)
    if n_channels != len(forcing_variables):
        raise ValueError(f"{n_channels} canaux de forcage pour {len(forcing_variables)} noms")
    if len(times) != n_days or n_nodes != r["n_nodes"]:
        raise ValueError(f"forcage {host.shape}, {len(times)} dates, {r['n_nodes']} troncons")
    steps = np.diff(np.asarray(times.values).astype("datetime64[D]")).astype(int)
    if not np.all(steps == 1):
        raise ValueError(f"dates non journalieres ou non contigues : pas {sorted(set(steps.tolist()))}")
    check_forcing_against_sources(host, r["parts_meta"], times, forcing_variables)

    # Forçage et ETP
    forcing_stats = write_forcing_and_etp(host, out_dir, forcing_variables, kc, args.block_days, t0)
    names_doc = []
    for k, name in enumerate(forcing_variables):
        unit, description = CHANNEL_DOC[name]
        names_doc.append({"index": k, "name": name, "unit": unit, "description": description})
    (out_dir / "forcing_names.json").write_text(json.dumps(names_doc, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out_dir / "dates.npy", np.asarray(times.values).astype("datetime64[D]"))
    stage("forcage, ETP et dates ecrits", t0)

    # Attributs statiques : attributs normalisés que reçoit le champ spatial, puis occupation brute
    territorial = td.territorial
    static_columns = [territorial.data.cpu().numpy().astype(np.float32)]
    static_names = [{"name": c, "kind": "territorial_normalized"} for c in territorial.columns]
    skipped_land_cover = []
    for key in sorted(r["land_cover"]):
        value = r["land_cover"][key]
        value = value.cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        if value.ndim != 1 or value.shape[0] != n_nodes:
            skipped_land_cover.append(f"{key} {tuple(value.shape)}")
            continue
        static_columns.append(value.astype(np.float32)[:, None])
        static_names.append({"name": key, "kind": "land_cover_raw"})
    static = np.concatenate(static_columns, axis=1)
    np.save(out_dir / "static.npy", static)
    (out_dir / "static_names.json").write_text(json.dumps(static_names, ensure_ascii=False, indent=1), encoding="utf-8")
    static_nan = {s["name"]: int(n) for s, n in zip(static_names, np.isnan(static).sum(axis=0)) if n}

    # Graphe et grandeurs par tronçon
    graph = td.graph
    edge_index = graph.edge_index.cpu().numpy().astype(np.int64)
    topo_order = graph.topo_order.cpu().numpy().astype(np.int64)
    if edge_index.size and edge_index.max() >= n_nodes:
        raise ValueError("arete vers un troncon hors du domaine")
    if not np.array_equal(np.sort(topo_order), np.arange(n_nodes)):
        raise ValueError("ordre topologique qui n'est pas une permutation des troncons")
    rank = np.empty(n_nodes, dtype=np.int64)
    rank[topo_order] = np.arange(n_nodes)
    if edge_index.size and not np.all(rank[edge_index[0]] < rank[edge_index[1]]):
        raise ValueError("ordre topologique incompatible avec les aretes")
    territory = np.empty(n_nodes, dtype=object)
    local_node_id = np.zeros(n_nodes, dtype=np.int64)
    local_index = np.zeros(n_nodes, dtype=np.int64)
    for name, node_ids, offset, size in r["parts_meta"]:
        territory[offset:offset + size] = name
        local_node_id[offset:offset + size] = np.asarray(node_ids, dtype=np.int64)
        local_index[offset:offset + size] = np.arange(size)
    coords = td.node_coords.cpu().numpy().astype(np.float64)
    graph_arrays = {
        "edge_index": edge_index,
        "topo_order": topo_order,
        "edge_travel_time_days": graph.travel_time_days.cpu().numpy().astype(np.int64),
        "edge_length_m": graph.edge_attr[:, 0].cpu().numpy().astype(np.float64),
        "is_lake": graph.is_lake.cpu().numpy().astype(bool),
        "lon": coords[:, 0],
        "lat": coords[:, 1],
        "territory": territory.astype(str),
        "local_node_id": local_node_id,
        "local_index": local_index,
    }
    for key, value in sorted(territorial.physical.items()):
        graph_arrays[key] = value.cpu().numpy().astype(np.float64)
    lakes = r["domain"].lake_geometry
    if lakes is not None:
        graph_arrays["lake_area_km2"] = lakes["area_km2"].cpu().numpy().astype(np.float64)
        graph_arrays["lake_rating_coefficient"] = lakes["k"].cpu().numpy().astype(np.float64)
        graph_arrays["lake_rating_exponent"] = lakes["beta"].cpu().numpy().astype(np.float64)
    np.savez(out_dir / "graph.npz", **graph_arrays)
    graph_nan = {k: int(np.isnan(v).sum()) for k, v in graph_arrays.items() if v.dtype.kind == "f" and np.isnan(v).any()}
    area_local = graph_arrays["area_km2_local"]
    stage("attributs et graphe ecrits", t0)

    # Stations : q_obs remis sur toute la période (load_domain le rend à partir du début de l'entraînement)
    start = int(td.train_slice.start)
    q_tail = td.q_obs.cpu().numpy().astype(np.float64)
    if q_tail.shape[0] != n_days - start:
        raise ValueError(f"q_obs {q_tail.shape} pour {n_days} jours et un debut d'entrainement au jour {start}")
    q_obs = np.full((n_days, q_tail.shape[1]), np.nan)
    q_obs[start:] = q_tail
    val_start = int(vd.val_slice.start)
    if not np.array_equal(q_obs[val_start:], vd.q_obs.cpu().numpy().astype(np.float64), equal_nan=True):
        raise ValueError("q_obs de validation decale par rapport a celui de l'entrainement")
    station_ids = [str(s) for s in r["station_ids"]]
    duplicated_ids = sorted({s for s in station_ids if station_ids.count(s) > 1})
    station_idx = td.station_idx.cpu().numpy().astype(np.int64)
    area_ratio = td.station_area_ratio.cpu().numpy().astype(np.float64)
    reconstructed = reconstructed_mask(q_obs, station_ids, times)
    np.savez(out_dir / "stations.npz", q_obs=q_obs.astype(np.float32), station_ids=np.asarray(station_ids), station_idx=station_idx, station_area_ratio=area_ratio, reconstructed=reconstructed, train_start=np.int64(start), train_stop=np.int64(td.train_slice.stop), val_start=np.int64(val_start), val_stop=np.int64(vd.val_slice.stop))
    stage("stations ecrites", t0)

    # Prélèvements et rejets nets, en m3/s dans le chargeur ; positifs quand le tronçon reçoit de l'eau
    w = td.withdrawals
    withdrawal_arrays = {}
    withdrawal_counts = {}
    for label, cols, vals in (("surface", w._cols, w._vals), ("gw", w._cols_gw, w._vals_gw)):
        nodes = cols.cpu().numpy().astype(np.int64)
        values = vals.cpu().numpy().astype(np.float32)
        if nodes.size == 0:
            values = np.zeros((n_days, 0), dtype=np.float32)
        if values.shape != (n_days, nodes.size):
            raise ValueError(f"prelevements {label} : forme {values.shape} pour {n_days} jours et {nodes.size} troncons")
        withdrawal_arrays[f"{label}_nodes"] = nodes
        withdrawal_arrays[f"{label}_m3s"] = values
        # Même conversion que le modèle : mm/j = m3/s x 86,4 / aire locale en km2 (model.py)
        withdrawal_arrays[f"{label}_mm_per_day"] = (values * 86.4 / np.maximum(area_local[nodes], 1e-3)).astype(np.float32)
        withdrawal_counts[label] = (int(nodes.size), float(values.mean(axis=0).sum()) if nodes.size else 0.0)
    np.savez(out_dir / "withdrawals.npz", **withdrawal_arrays)
    stage("prelevements ecrits", t0)

    # Rapport
    n_stations = q_obs.shape[1]
    n_attributes = static.shape[1]
    first_day = str(times[0].date())
    last_day = str(times[-1].date())
    disk_gb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / 1e9
    finite_q = int(np.isfinite(q_obs).sum())
    finite_before = int(np.isfinite(q_obs[:start]).sum())
    elapsed = time.time() - t0
    _rss, peak = memory_gb()
    lines = [
        "# Domaine extrait pour le modèle de graphe",
        "",
        f"Domaine de {len(r['parts_meta'])} territoire(s) ({', '.join(p[0] for p in r['parts_meta'])}), chargé par `meandre.run.province_data.load_domain` avec la recette `{args.recipe}`, réglages résolus comme dans le pilote. Extraction du {time.strftime('%Y-%m-%d')} en {elapsed / 60:.1f} min, pointe de mémoire {peak:.1f} Go, {disk_gb:.2f} Go sur disque.",
        "",
        "Commande :",
        "",
        "```",
        "python " + " ".join(sys.argv),
        "```",
        "",
        f"Dimensions : T = {n_days} jours, du {first_day} au {last_day} ; N = {n_nodes} tronçons ; F = {n_channels} canaux de forçage ; A = {n_attributes} attributs statiques ; G = {n_stations} stations ; E = {edge_index.shape[1]} arêtes.",
        "",
        "## Fichiers",
        "",
        f"- `forcing.npy` : float32 (T, N, F), à lire par `np.load(..., mmap_mode='r')`. Canaux dans l'ordre de `forcing_names.json` : " + " ; ".join(f"{d['name']} en {d['unit']}, {d['description']}" for d in names_doc) + ". Valeurs manquantes par canal : " + ", ".join(f"{n} {c}" for n, c in zip(forcing_variables, forcing_stats["nan"])) + ".",
        f"- `etp.npy` : float32 (T, N), évapotranspiration de référence de Penman-Monteith FAO-56 en mm/j, calculée par `ETModule.penman_monteith` (meandre/vertical/evapotranspiration.py), la fonction qu'appelle la colonne, à partir de Tmin, Tmax, Rn, u2 et ea, multipliée par le coefficient cultural de référence de la recette, K_c = {kc:g} (`[literature_prior] K_c`). Moyenne {forcing_stats['etp_mean']:.3f} mm/j, maximum {forcing_stats['etp_max']:.2f} mm/j, {forcing_stats['etp_nan']} valeurs manquantes. Ce n'est pas la demande qu'applique le modèle : la colonne la multiplie par le K_c appris par tronçon, module ce K_c par la phénologie des feuillus et des grandes cultures, et la réduit sous le couvert nival simulé (`[column] penman_snow`), trois termes qui dépendent de paramètres appris ou de l'état simulé.",
        "- `dates.npy` : datetime64[D] (T,), jours consécutifs.",
        f"- `static.npy` : float32 (N, A). Colonnes nommées dans `static_names.json` : {sum(s['kind'] == 'territorial_normalized' for s in static_names)} attributs territoriaux normalisés sur les statistiques provinciales, tels que le champ spatial les reçoit (`territorial.data`), puis {sum(s['kind'] == 'land_cover_raw' for s in static_names)} fractions et grandeurs brutes d'occupation et de milieux humides des projets Hydrotel (`land_cover` de load_domain). Valeurs manquantes : " + (", ".join(f"{k} {v}" for k, v in static_nan.items()) or "aucune") + ".",
        "- `graph.npz` : `edge_index` (2, E), de l'amont vers l'aval ; `topo_order` (N,), amont d'abord ; `edge_travel_time_days` et `edge_length_m` (E,), temps de transfert entier et longueur du tronçon amont de l'arête ; `is_lake` (N,), tronçon lac ; `lon`, `lat` en degrés ; `territory`, `local_node_id` (identifiant PHYSITEL du tronçon), `local_index` (indice dans le territoire) ; grandeurs physiques non normalisées : " + ", ".join(f"`{k}`" for k in sorted(territorial.physical)) + ". `area_km2_local` est l'aire locale du sous-bassin du tronçon (conversion mm/j vers m3/s : Q = écoulement x aire / 86,4), `area_km2_physical` l'aire drainée cumulée. " + ("`lake_area_km2`, `lake_rating_coefficient`, `lake_rating_exponent` : surface et loi hauteur-débit des lacs routés lues dans troncon.trl, NaN hors lac routé. " if lakes is not None else "Géométrie des lacs indisponible pour au moins un territoire. ") + "Valeurs manquantes : " + (", ".join(f"{k} {v}" for k, v in graph_nan.items()) or "aucune") + ".",
        f"- `stations.npz` : `q_obs` float32 (T, G) en m3/s, NaN sans mesure ; `station_ids` (« territoire:station »), `station_idx` (tronçon de la station), `station_area_ratio` ; `reconstructed` (T, G), vrai pour un débit que l'organisme a reconstitué (indicateur `reconstructed` des bases DuckDB), {int(reconstructed.sum())} valeurs sur {finite_q} ; bornes des tranches d'entraînement et de validation du pilote, en indices de jour. La recette pose `[stations] area_ratio`, donc `q_obs` est déjà rapporté à l'aire du tronçon : l'observé brut vaut `q_obs / station_area_ratio`. Le chargeur rend les débits à partir du début de l'entraînement (jour {start}) : les {start} premiers jours, mise en régime, sont NaN par construction ({finite_before} valeurs finies avant ce jour).",
        f"- `withdrawals.npz` : prélèvements et rejets nets en représentation creuse, seuls les tronçons qui ont au moins une valeur non nulle. `surface_nodes` ({withdrawal_counts['surface'][0]} tronçons) et `gw_nodes` ({withdrawal_counts['gw'][0]} tronçons) donnent les indices ; `surface_m3s`, `gw_m3s` (T, k) en m3/s, unité du chargeur ; `surface_mm_per_day`, `gw_mm_per_day` (T, k) en mm/j sur l'aire locale, par la conversion du modèle (m3/s x 86,4 / aire locale en km2). Signe : positif quand le tronçon reçoit de l'eau (rejet), négatif pour un prélèvement. Le terme de surface s'applique au débit du tronçon, le terme souterrain au stock de nappe. Somme des moyennes : {withdrawal_counts['surface'][1]:.3f} m3/s en surface, {withdrawal_counts['gw'][1]:.3f} m3/s en souterrain.",
        "",
    ]
    if duplicated_ids:
        lines.append(f"Attention : identifiants de station en double dans `station_ids` : {', '.join(duplicated_ids)}.")
        lines.append("")
    if skipped_land_cover:
        lines.append(f"Grandeurs d'occupation écartées de `static.npy` (forme autre que (N,)) : {', '.join(skipped_land_cover)}.")
        lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"[extraction] T={n_days} N={n_nodes} F={n_channels} A={n_attributes} G={n_stations} E={edge_index.shape[1]} | {first_day}..{last_day}")
    print(f"[extraction] forcage : NaN {dict(zip(forcing_variables, forcing_stats['nan']))} | moyennes {dict(zip(forcing_variables, [round(x, 3) for x in forcing_stats['mean']]))}")
    print(f"[extraction] minimums {dict(zip(forcing_variables, [round(x, 3) for x in forcing_stats['min']]))} | maximums {dict(zip(forcing_variables, [round(x, 3) for x in forcing_stats['max']]))}")
    print(f"[extraction] ETP moyenne {forcing_stats['etp_mean']:.3f} mm/j, max {forcing_stats['etp_max']:.2f}, NaN {forcing_stats['etp_nan']}")
    print(f"[extraction] statique NaN {static_nan} | graphe NaN {graph_nan} | ecartes {skipped_land_cover}")
    print(f"[extraction] stations : {finite_q} debits finis, {int(reconstructed.sum())} reconstitues, doubles {duplicated_ids}")
    print(f"[extraction] prelevements : {withdrawal_counts}")
    stage(f"termine, {disk_gb:.2f} Go dans {out_dir}", t0)


if __name__ == "__main__":
    main()
