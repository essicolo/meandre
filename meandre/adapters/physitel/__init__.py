"""Adaptateur PHYSITEL : un domaine depuis les bases québécoises construites sur les plateformes.

Tout ce qui est propre au Québec et à PHYSITEL vit ici : la base DuckDB d'un territoire, son
forçage NetCDF, la normalisation des attributs sur les statistiques provinciales, les cibles
CanSWE, le poids hors neige tiré de NEISIM, la gravimétrie GRACE. Le modèle et le pilote ne
voient que le `Domain` qui en sort, et son manifeste dit d'où vient chaque pièce.

Ce que cet adaptateur assemble reproduit exactement ce que `joint_data.load_region` assemblait
jusqu'au 2026-10-26 ; la passe à poids gelés sert de preuve. Les pièces que le pilote lit encore
lui-même (occupation brute du projet, texture SIIGSOL, classe de drainage, champ de conductivité
souterraine) sont inscrites au manifeste dès maintenant, et migreront ici à l'étape 2.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from meandre.data.basin_cache import BasinCache
from meandre.domain import Domain, Manifest, Observation, register
from meandre.spatial.territorial import TerritorialFeatures
from meandre.utils import paths as _paths
from meandre.utils import settings as _settings

FORCING_VARIABLES = ["P", "Tmin", "Tmax", "Rn", "u2", "ea"]
QC_RAW = f"{_paths.DATA_ROOT}/quebec/territorial-raw-QC.parquet"
QC_STATS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "territorial_stats_QC.csv")
# Bases et forçages propres à un territoire, hors de la famille québécoise (banc SLSO historique).
LEGACY_FORCINGS = {"slso": f"{_paths.DATA_ROOT}/slso/forcing-casr-corr.nc"}
LEGACY_DBS = {"slso": ".runs/slso/data/slso.duckdb"}


def build_database(project_dir, path, normalized: bool = True) -> BasinCache:
    """Lit un projet PHYSITEL/Hydrotel et écrit la base DuckDB du territoire (ingestion)."""
    from meandre.adapters.physitel.physitel_loader import load_hydrotel
    hydro = load_hydrotel(project_dir, normalized=normalized, device=None)
    cache = BasinCache(path)
    cache.write(hydro, source=str(project_dir))
    return cache


def database_path(name: str) -> str:
    """Base du territoire : la famille québécoise dès qu'elle existe, le banc historique sinon."""
    special = LEGACY_DBS.get(name)
    common = f"{_paths.DATA_ROOT}/quebec/{name}.duckdb"
    if special and os.path.exists(special) and not os.path.exists(common):
        return special
    if special and os.path.exists(common):
        print(f"[base] {name} : {os.path.basename(common)} (famille quebecoise) plutot que le banc historique {special}")
    return common


def forcing_path(name: str) -> str:
    """Forçage selon `forcing.suffix` ; `-none` est CaSR brut sans suffixe. Aucun repli silencieux."""
    sfx = _settings.raw("forcing.suffix")
    if sfx == "-none":
        fx = f"{_paths.DATA_ROOT}/quebec/forcing-{name}.nc"
        if not os.path.exists(fx):
            raise FileNotFoundError(f"{name}: CaSR brut demandé mais {fx} absent")
        return fx
    if sfx:
        fx = f"{_paths.DATA_ROOT}/quebec/forcing-{name}{sfx}.nc"
        if os.path.exists(fx):
            return fx
        if name not in LEGACY_FORCINGS:
            raise FileNotFoundError(f"{name}: forcage '{sfx}' demande mais {fx} absent. Aucun repli : un point de reprise evalue sur un autre forcage que le sien rend un score faux.")
        print(f"[forcage] {name}: suffixe '{sfx}' introuvable, fichier propre du territoire utilise ({os.path.basename(LEGACY_FORCINGS[name])})")
    return LEGACY_FORCINGS.get(name, f"{_paths.DATA_ROOT}/quebec/forcing-{name}-budyko.nc")


def _normalized_on_province(name: str, local: TerritorialFeatures, device, manifest: Manifest) -> TerritorialFeatures:
    """Attributs normalisés sur les statistiques provinciales, non territoriales.

    Sans cela le tronçon médian de chaque territoire arrive au champ avec des attributs proches
    de zéro et le modèle ne distingue pas les territoires (2026-07-31). Retombe sur la
    normalisation locale si le brut est absent."""
    if not (os.path.exists(QC_RAW) and os.path.exists(QC_STATS)):
        return local
    manifest.add("attributes_raw_province", QC_RAW, "PHYSITEL, agrégé par territoire", "attributes")
    manifest.add("attributes_stats_province", QC_STATS, "statistiques de normalisation", "attributes")
    try:
        raw = pd.read_parquet(QC_RAW)
        raw = raw[raw["region"] == name]
        if len(raw) != local.data.shape[0]:
            return local
        stats = pd.read_csv(QC_STATS, index_col=0)
        cols = list(local.columns)
        arr = np.stack([((raw[c].values - stats.loc[c, "mean"]) / (stats.loc[c, "std"] + 1e-9)) for c in cols], axis=1).astype(np.float32)
        return TerritorialFeatures(data=torch.tensor(arr, device=device), columns=cols, physical=local.physical)
    except Exception:
        return local


def project_dir(name: str, member: str = "LN24HA") -> str:
    """Projet Hydrotel d'un territoire pour un membre de l'ensemble (LN24HA par défaut)."""
    return f"{_paths.PLATFORMS_ROOT}/{member}/{name.upper()}_{member}_2020"


def land_cover(name: str, node_ids, device, project: str | None = None) -> tuple[dict, dict | None]:
    """Occupation brute par classe et géométrie des milieux humides isolés, et phénologie du projet."""
    from meandre.adapters.physitel.hydrotel_calib import load_wetlands, load_land_cover, load_phenology
    pl = project or project_dir(name)
    lc = load_land_cover(pl, node_ids, device=device)
    lc.update(load_wetlands(pl, node_ids, device=device))
    return lc, load_phenology(pl)


def texture_conductivity(name: str, node_ids, n_nodes: int) -> dict:
    """Conductivité de texture par couche (SIIGSOL, PHYSITEL en repli) et source par tronçon."""
    from meandre.adapters.physitel.texture_bounds import texture_conductivity as _tc
    return _tc(_paths.data_path("quebec", f"{name}.duckdb"), n_nodes, QC_RAW, name, node_ids=node_ids)


def texture_fractions(name: str, node_ids, n_nodes: int) -> dict:
    """Fractions (sable, argile) par couche (SIIGSOL, PHYSITEL en repli), pour les priors."""
    from meandre.adapters.physitel.texture_bounds import texture_fractions as _tf
    return _tf(_paths.data_path("quebec", f"{name}.duckdb"), n_nodes, QC_RAW, name, node_ids=node_ids)


def deposit_thickness(name: str, node_ids, manifest: Manifest | None = None) -> np.ndarray | None:
    """Épaisseur des dépôts quaternaires (SIGEOM) par tronçon, NaN sans couverture ; None sans table."""
    path = f"{_paths.DERIVED_ROOT}/auxiliaires/epaisseur-depots-troncons.parquet"
    if not os.path.exists(path):
        return None
    if manifest is not None:
        manifest.add("deposit_thickness", path, "SIGEOM, zones morphosédimentologiques", "layer thickness prior")
    d = pd.read_parquet(path)
    d = d[d.region.str.lower() == name.lower()].set_index("troncon")
    return d.epaisseur_m.reindex(np.asarray(node_ids, dtype=int)).to_numpy(dtype=float)


def measured_impervious(name: str, node_ids, table: str) -> np.ndarray:
    """Fraction réellement imperméable par tronçon (par exemple le bâti ESA WorldCover), NaN pour
    un tronçon absent de la table ; remplace la classe d'usage urbain de PHYSITEL (R455)."""
    t = pd.read_parquet(table)
    t = t[t.territory.str.lower() == name.lower()].set_index("node_id")["impervious"]
    return t.reindex(np.asarray(node_ids, dtype=int)).to_numpy(dtype=float)


def substratum_ceiling(name: str, node_ids, table: str) -> np.ndarray:
    """Plafond de percolation par le matériau sous le sol, en mm/j, par tronçon ; NaN hors table."""
    t = pd.read_parquet(table)
    t = t[t.region.str.lower() == name.lower()].set_index("troncon")["plafond_mm_j"]
    return t.reindex(np.asarray(node_ids, dtype=int)).to_numpy(dtype=float)


def drainage_class(name: str, node_ids, table: str) -> np.ndarray:
    """Classe de drainage des Pédo-paysages par tronçon, NaN sans couverture."""
    td = pd.read_parquet(table)
    tt = td[td.region.str.lower() == name.lower()].set_index("troncon")
    return tt.drainage.where(tt.couv_drainage > 0).reindex(np.asarray(node_ids, dtype=int)).to_numpy(dtype=float)


def lake_geometry(name: str, node_ids, n_nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surface (km2), coefficient et exposant de la loi hauteur-débit des lacs routés, lus dans troncon.trl."""
    from pathlib import Path
    surf, c, k = (np.full(n_nodes, np.nan) for _ in range(3))
    pt = Path(project_dir(name)) / "physitel" / "troncon.trl"
    if not pt.exists():
        return surf, c, k
    lines = [l.strip() for l in pt.read_text(encoding="latin-1").splitlines() if l.strip()]
    rows = {}
    for l in lines[3:]:
        t = l.split()
        if int(t[1]) != 1:
            ptr = 4 + int(t[3])
            rows[int(t[0])] = (float(t[ptr]) / 1e6, float(t[ptr + 2]), float(t[ptr + 3]))
    idx = {int(i): j for j, i in enumerate(node_ids)}
    for tid, (s2, c2, k2) in rows.items():
        if tid in idx:
            surf[idx[tid]], c[idx[tid]], k[idx[tid]] = s2, c2, k2
    return surf, c, k


def load_domain(name: str, date_start: str, date_end: str, device="cuda", observations: set[str] | None = None, drainage_table: str | None = None, ceiling_table: str | None = None) -> Domain:
    """Domaine d'un territoire PHYSITEL sur une fenêtre de dates.

    `observations` : noms des observations à charger parmi discharge, et, snow, swe_mass, tws ;
    `None` charge discharge, et et tws, comme le pilote. Une observation demandée mais absente
    de la source est omise du domaine, et dite.
    """
    name = name.lower()
    wanted = {"discharge", "et", "tws"} if observations is None else set(observations)
    manifest = Manifest(name)
    db_path, fx_path = database_path(name), forcing_path(name)
    manifest.add("database", db_path, "PHYSITEL, observations CEHQ/HYDAT, MOD16, GRACE, prélèvements io-eau", "network, attributes, observations, state")
    manifest.add("forcing", fx_path, "CaSR" if "casr" in fx_path else os.path.basename(fx_path), "forcing")

    cache = BasinCache(db_path)
    h = cache.load(device=device)
    graph, territorial = h["graph"], h["territorial"]
    # Les caches DuckDB construits avant BASE_HILLSLOPE_SATURATED n'ont pas
    # encore la longueur de versant. Ils portent toutefois l'aire locale, et
    # le projet PHYSITEL demeure la source de la longueur du troncon : on
    # reconstitue donc ce seul attribut physique sans changer les entrees du
    # champ spatial ni reconstruire toutes les bases.
    if territorial.get_physical("hillslope_length_m") is None:
        from meandre.adapters.physitel.physitel_loader import _parse_reach
        reaches = _parse_reach(Path(project_dir(name)) / "physitel" / "troncon.trl")
        reach_lengths = {int(r["id"]): float(r["length_m"]) for r in reaches}
        local_area = territorial.get_physical("area_km2_local")
        if local_area is None:
            raise ValueError(f"{name}: aire locale absente du cache, longueur de versant impossible")
        length = torch.as_tensor([reach_lengths.get(int(rid), float("nan")) for rid in h["node_ids"]],
                                 dtype=local_area.dtype, device=local_area.device)
        if not torch.isfinite(length).all() or torch.any(length <= 0):
            raise ValueError(f"{name}: longueur de riviere absente ou nulle, longueur de versant impossible")
        territorial.physical["reach_length_m"] = length
        territorial.physical["hillslope_length_m"] = local_area * 1e6 / (2.0 * length)
        print(f"[domaine] {name}: longueur de versant reconstituee depuis le cache et troncon.trl")
    attribute_columns = list(territorial.columns) + list(territorial.physical)
    if _settings.raw("spatial.global_normalization", "0") == "1":
        territorial = _normalized_on_province(name, territorial, device, manifest)

    import xarray as xr
    print(f"[forcage] {name}: {os.path.basename(fx_path)}")
    d = xr.open_dataset(fx_path)
    F = d["forcing"].values[:, :, :len(FORCING_VARIABLES)]   # (T, N, 6) ; le banc SLSO a 7 canaux
    times = pd.to_datetime(d["time"].values)
    d.close()
    assert str(times[0])[:10] == date_start and str(times[-1])[:10] == date_end, f"{name}: fenêtre forçage {times[0]}..{times[-1]} pour {date_start}..{date_end}"
    # FENETRE COURTE (debug.simulate_end) : le fichier couvre toujours toute la fenetre, verifiee
    # ci-dessus ; on n'en garde que le debut, et toutes les observations suivent la meme fin.
    _end = _settings.get("debug.simulate_end")
    if _end:
        _k = int(np.searchsorted(times.values, np.datetime64(_end), side="right"))
        F, times = F[:_k], times[:_k]
        date_end = str(times[-1].date())
        print(f"[domaine] {name}: fenetre courte, simulation jusqu'au {date_end} ({_k} jours)")
    # BANC FICTIF (forcing.synthetic) : une meteo fabriquee, la meme pour tous les troncons, remplace
    # le forcage ; les reponses ne different plus que par les parametres et les attributs du troncon.
    _synthetic = _settings.get("forcing.synthetic")
    forcing_variables = list(FORCING_VARIABLES)
    if _synthetic:
        _table = pd.read_csv(_synthetic)
        _cols = FORCING_VARIABLES
        _syn = _table[_cols].to_numpy(dtype=np.float32)
        if len(_syn) < len(times):
            raise ValueError(f"forcage fictif {_synthetic} : {len(_syn)} jours pour une fenetre de {len(times)} (poser debug.simulate_end)")
        F = np.broadcast_to(_syn[:len(times), None, :], (len(times), F.shape[1], len(_cols))).copy()
        forcing_variables = _cols
        print(f"[domaine] {name}: forcage fictif {os.path.basename(_synthetic)}, identique sur les {F.shape[1]} troncons")
    forcing = torch.tensor(F, dtype=torch.float32, device=device)
    n_nodes = h["n_nodes"]

    obs: dict[str, Observation] = {}
    if "discharge" in wanted:
        o = cache.load_observations(date_start=date_start, date_end=date_end, min_valid_days=365)
        station_node_map = o["station_node_map"]
        node_of = {}
        for sid, ni in station_node_map.items():
            node_of.setdefault(int(ni), []).append(str(sid))
        nodes = sorted(node_of)
        doubles = {ni: v for ni, v in node_of.items() if len(v) > 1}
        if doubles:
            print(f"[stations] {len(doubles)} noeud(s) vises par plusieurs stations, une seule retenue par noeud : {doubles}")
        sites = [sorted(node_of[ni])[0] for ni in nodes]
        values = torch.from_numpy(o["discharge"][:, nodes]).to(device) if nodes else torch.full((len(times), 0), float("nan"), device=device)
        obs["discharge"] = Observation("discharge", values, "site", sites, torch.tensor(nodes, dtype=torch.long, device=device), origin="CEHQ, HYDAT")
    if "et" in wanted:
        et = cache.load_modis_et(date_start, date_end, device=device)
        if et is not None:
            weight = None
            tau = _settings.raw("evaporation.mod16_snow_scale_mm")
            if tau:
                fz = f"{_paths.DERIVED_ROOT}/auxiliaires/neisim-{name}.npz"
                if not os.path.exists(fz):
                    raise FileNotFoundError(f"poids hors neige : NEISIM absent, {fz} (build_neisim_targets.py)")
                manifest.add("swe_neisim", fz, "NEISIM", "weight of et")
                zz = np.load(fz)
                vv = torch.tensor(np.nan_to_num(zz["valeurs"], nan=0.0), dtype=torch.float32)
                if _end:
                    vv = vv[:len(times)]   # fenetre courte : la serie NEISIM couvre toute la fenetre
                assert vv.shape[0] == len(times), f"{name}: axe de temps NEISIM {vv.shape[0]} vs {len(times)}"
                # Sur le processeur : 125 Mo sur l'Outaouais ; l'entraîneur n'en extrait que la tranche du bloc.
                weight = torch.ones(len(times), n_nodes, dtype=torch.float32)
                weight[:, torch.tensor(zz["node_idx"], dtype=torch.long)] = torch.exp(-vv / float(tau))
                print(f"[et] {name}: terme MOD16 pondere hors neige, w = exp(-SWE NEISIM / {float(tau):g} mm), poids moyen {float(weight.mean()):.2f}")
            obs["et"] = Observation("et", et, "node", weight=weight, origin="MOD16")
    if "snow" in wanted:
        sn = cache.load_modis_snow(date_start, date_end, device=device)
        if sn is not None:
            obs["snow"] = Observation("snow", sn, "node", origin="MOD10")
    if "swe_mass" in wanted and cache.has_canswe():
        from meandre.data.canswe_loader import build_swe_targets
        measured, sit = cache.load_canswe(date_start, date_end)
        values, nodes, kept = build_swe_targets(measured, sit, times)
        if values is None:
            print(f"[canswe] {name}: aucun site ne passe les filtres de representativite -> observation swe_mass omise")
        else:
            print(f"[canswe] {name}: {len(kept)}/{len(sit)} sites retenus, {int(torch.isfinite(values).sum())} releves de masse")
            obs["swe_mass"] = Observation("swe_mass", values.to(device), "site", [str(s) for s in kept], nodes.to(device), origin="CanSWE")
    if "tws" in wanted:
        import duckdb
        con = duckdb.connect(db_path, read_only=True)
        if "grace_tws" in [t[0] for t in con.execute("show tables").fetchall()]:
            g = con.execute("select date, tws_mm from grace_tws where quality_ok = true order by date").fetchdf()
            tws = torch.full((len(times),), float("nan"), device=device)
            ad = times.normalize()
            for dt, val in zip(pd.to_datetime(g["date"]), g["tws_mm"].values):
                target = pd.Timestamp(year=dt.year, month=dt.month, day=15)
                dd = np.abs((ad - target).days.values)
                i = int(dd.argmin())
                if dd[i] <= 20:
                    tws[i] = float(val)
            obs["tws"] = Observation("tws", tws, "domain", origin="GRACE")
        con.close()

    withdrawals = cache.load_withdrawals(date_start, date_end, device=device)
    # Pièces encore lues par le pilote lui-même, inscrites pour que leur empreinte soit dans la recette.
    for key, path, origin, role in (
        ("drainage_class", f"{_paths.DERIVED_ROOT}/auxiliaires/slc-drainage-troncons.parquet", "Pédo-paysages du Canada", "percolation ceiling"),
        ("physitel_reaches", f"{_paths.PLATFORMS_ROOT}/LN24HA/{name.upper()}_LN24HA_2020/physitel/troncon.trl", "PHYSITEL", "reach areas, land cover"),
    ):
        if os.path.exists(path):
            manifest.add(key, path, origin, role)

    node_ids = h["node_ids"]
    pieces = {}
    if os.path.exists(project_dir(name)):
        try:
            pieces["land_cover"], pieces["phenology"] = land_cover(name, node_ids, device)
        except Exception as e:
            print(f"[adaptateur] {name}: occupation du projet non chargee ({type(e).__name__}: {e})")
        s, c, k = lake_geometry(name, node_ids, n_nodes)
        # En double precision : le pilote derive k = c / surface en float64 avant de passer en float32,
        # et un arrondi plus tot change le debit au dixieme de millieme.
        pieces["lake_geometry"] = {"area_km2": torch.tensor(s, dtype=torch.float64), "k": torch.tensor(c, dtype=torch.float64), "beta": torch.tensor(k, dtype=torch.float64)}
        if os.path.isdir(f"{project_dir(name)}/hgm"):
            from meandre.adapters.physitel.hgm_loader import read_hgm
            try:
                pieces["hgm_kernel"] = read_hgm(project_dir(name), node_ids)
                manifest.add("hgm", f"{project_dir(name)}/hgm", "Hydrotel", "hillslope kernel")
            except Exception as e:
                print(f"[adaptateur] {name}: noyau de versant non charge ({type(e).__name__}: {e})")
    try:
        pieces["texture_conductivity"] = texture_conductivity(name, node_ids, n_nodes)
    except Exception as e:
        print(f"[adaptateur] {name}: conductivite de texture non chargee ({type(e).__name__}: {e})")
    if drainage_table and os.path.exists(drainage_table):
        pieces["drainage_class"] = drainage_class(name, node_ids, drainage_table)
    if ceiling_table:
        pieces["substratum_ceiling_mm_per_day"] = substratum_ceiling(name, node_ids, ceiling_table)
        manifest.add("substratum_ceiling", ceiling_table, "carte écoforestière, SIGEOM, conductivités de littérature", "percolation ceiling")
    try:
        pieces["texture_fractions"] = texture_fractions(name, node_ids, n_nodes)
    except Exception as e:
        print(f"[adaptateur] {name}: fractions de texture non chargees ({type(e).__name__}: {e})")
    pieces["deposit_thickness_m"] = deposit_thickness(name, node_ids, manifest)
    domain = Domain(name=name, node_ids=node_ids, node_coords=h["node_coords"], graph=graph, attributes=territorial, attribute_columns=attribute_columns, forcing=forcing, forcing_variables=forcing_variables, times=times, initial_state=h["initial_state"], withdrawals=withdrawals, observations=obs, manifest=manifest, **pieces)
    issues = domain.validate()
    if issues:
        raise ValueError(f"domaine {name} invalide : " + " ; ".join(issues))
    register(manifest)
    print("[domaine] " + domain.summary())
    return domain
