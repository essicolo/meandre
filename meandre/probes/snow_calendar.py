"""Sonde du calendrier de fonte : le module de neige seul, sur le forçage et les paramètres du pilote, pour une grille de multiplicateurs du facteur de fonte et de décalages du seuil de fonte, jugé par tronçon contre une grille de neige de référence (NEISIM).

Motif (registre R634) : le débit n'identifie pas la carte de fonte. Deux entraînements de la même province donnent des facteurs de fonte qui diffèrent de 0,5 à 2,75 fois selon le tronçon, et le manteau du profil unifié fond 2 à 5 jours avant celui de NEISIM. Le manteau ne dépend que de la météo, du couvert et de deux paramètres par tronçon ; il se cale donc à part, sans sol ni routage, en quelques secondes par variante.

Ce qui est comparé est le CALENDRIER, jamais la quantité : pour chaque hiver et chaque tronçon, les dates où le manteau repasse sous des fractions données de son propre maximum. Le maximum simulé vaut 1,35 fois celui de NEISIM (précipitation de CaSR contre celle de NEISIM) ; une comparaison en millimètres retirerait un quart de la neige.

Le pilote appelle `run_snow_calendar` quand `probe.snow_calendar` nomme un fichier TOML :

    output = "calendrier.npz"
    multipliers = [0.6, 0.8, 1.0, 1.2]     # facteur sur le facteur de fonte des trois classes de couvert
    offsets = [-0.5, 0.0, 0.5]             # degrés ajoutés au seuil de fonte
    fit_winters = [2002, 2018]             # hivers du calage, bornes comprises
    check_winters = [2019, 2024]           # hivers de vérification, jamais lus par le calage
    fractions = [0.75, 0.5, 0.1]           # part du maximum de l'hiver
    min_peak_mm = 30.0                     # hivers sans manteau écartés

Mode absolu (`absolute = true`) : les valeurs de la grille ne multiplient plus la carte apprise, elles la remplacent. `multipliers` porte alors l'échelle de fonte elle-même (le facteur de fonte de chaque classe de couvert de la colonne, multiplié par cette échelle, la même sur tous les tronçons) et `offsets` le seuil de fonte en degrés. Le calage ne dépend plus d'aucun modèle entraîné : il ne lit que la météo, le couvert et la grille de référence.

Tranches d'altitude (`bands = "hypsometrie.parquet"`, `lapse_c_per_km = -6.5`) : la table porte, par tronçon, l'écart en mètres de l'altitude moyenne de tranches de surface égale à celle du tronçon (colonnes dz_1 à dz_K). Le module de neige tourne alors une fois par tranche, les températures minimale et maximale décalées du gradient thermique multiplié par cet écart, et le manteau du tronçon est la moyenne des tranches. Aucun paramètre n'est ajouté : le relief vient du modèle numérique de terrain, le gradient est déclaré.

Relevés au sol (`ground_sites = "releves.parquet"`, colonnes site, node, date, swe_mm) : chaque variante est aussi jugée contre le calendrier mesuré aux sites du réseau de neige au sol, au tronçon le plus proche de chaque site, par `ground_calendar_errors` (part du manteau de mars encore présente aux relevés suivants, simulée moins mesurée). La sortie porte alors, par variante et par site, l'écart moyen et l'écart absolu moyen des hivers du calage et de vérification.

Limite assumée : la pluie retenue par le couvert (`column.canopy_interception`) n'est pas retirée de la pluie reçue par le manteau ; la sortie porte le manteau de la variante neutre aux tronçons des stations, pour le comparer à celui d'une simulation complète.
"""
from __future__ import annotations

import time
import tomllib

import numpy as np
import pandas as pd
import torch

from meandre.hydrotel.snow import DegreJourModifie, init_state as snow_init_state


def depletion_days(swe: torch.Tensor, fractions, min_peak_mm: float):
    """Calendrier de fonte d'un hiver. `swe` (jours, tronçons), en mm, sur la fenêtre de l'hiver.

    Rend le maximum par tronçon et, pour chaque fraction, le rang dans la fenêtre du premier jour, après celui du maximum, où le manteau passe sous cette fraction du maximum. NaN si le maximum est sous `min_peak_mm`, si le manteau n'est pas connu tout l'hiver, ou si le seuil n'est pas atteint dans la fenêtre.
    """
    known = torch.isfinite(swe).all(0)
    w = torch.nan_to_num(swe, nan=0.0)
    peak, at = w.max(0)
    rank = torch.arange(w.shape[0], device=w.device)[:, None]
    after = rank > at[None, :]
    days = []
    for fraction in fractions:
        below = after & (w < float(fraction) * peak[None, :])
        first = below.to(torch.float32).argmax(0).to(torch.float32)
        ok = below.any(0) & known & (peak >= float(min_peak_mm))
        days.append(torch.where(ok, first, torch.full_like(first, float("nan"))))
    return peak, torch.stack(days)


def winter_windows(dates, first: int, last: int) -> dict[int, tuple[int, int]]:
    """Fenêtre de chaque hiver, du 1er novembre au 31 juillet, en indices de `dates` ; un hiver porte l'année de sa fonte. Les hivers que les dates ne couvrent pas en entier sont omis."""
    dates = pd.DatetimeIndex(dates)
    out = {}
    for year in range(int(first), int(last) + 1):
        inside = np.flatnonzero((dates >= f"{year - 1}-11-01") & (dates <= f"{year}-07-31"))
        if len(inside) and str(dates[inside[0]])[:10] == f"{year - 1}-11-01" and str(dates[inside[-1]])[:10] == f"{year}-07-31":
            out[year] = (int(inside[0]), int(inside[-1]) + 1)
    return out


def snow_only(column, forcing: torch.Tensor, day_of_year, p_snow: dict, temperature_offset=None) -> torch.Tensor:
    """Manteau (mm, jours × tronçons, sur le processeur) du module de neige de la colonne, seul, avec la partition pluie-neige de la colonne. `temperature_offset` (tronçons, degrés) s'ajoute aux températures minimale et maximale."""
    if getattr(column, "sublimation_mode", None) == "kuzmin":
        raise NotImplementedError("sonde du calendrier de fonte : la sublimation de Kuzmin n'y est pas portée")
    n_days, n_nodes = forcing.shape[0], forcing.shape[1]
    state = snow_init_state(n_nodes, device=forcing.device, dtype=forcing.dtype)
    swe = torch.empty((n_days, n_nodes), dtype=torch.float32)
    sw_channel = getattr(column, "sw_channel", None)
    for t in range(n_days):
        day = forcing[t]
        precipitation, tmin, tmax, vapour = day[:, 0], day[:, 1], day[:, 2], day[:, 5]
        if temperature_offset is not None:
            tmin, tmax = tmin + temperature_offset, tmax + temperature_offset
        rain, snowfall = column._split_precip(precipitation, tmin, tmax, ea=vapour)
        doy = day_of_year[t]
        doy = doy.to(precipitation.dtype) if torch.is_tensor(doy) else torch.tensor(float(doy), dtype=precipitation.dtype, device=precipitation.device)
        _, state = column.snow(tmin, tmax, rain, snowfall, doy, state, p_snow, sw_in=(day[:, sw_channel] if sw_channel is not None else None))
        swe[t] = state["couvert_nival_mm"].detach().float().cpu()
    return swe


def banded_snow(column, forcing: torch.Tensor, day_of_year, p_snow: dict, relief_m: torch.Tensor, lapse_c_per_km: float) -> torch.Tensor:
    """Manteau du tronçon, moyenne de tranches d'altitude de surface égale. `relief_m` (tranches, tronçons) : écart de l'altitude de chaque tranche à celle du tronçon, en mètres ; la température de la tranche est celle du tronçon plus le gradient (degrés par kilomètre) fois cet écart."""
    total = None
    for band in relief_m:
        swe = snow_only(column, forcing, day_of_year, p_snow, temperature_offset=(float(lapse_c_per_km) / 1000.0 * band).to(device=forcing.device, dtype=forcing.dtype))
        total = swe if total is None else total + swe
    return total / float(relief_m.shape[0])


def variant_parameters(p_snow: dict, multiplier: float, offset: float) -> dict:
    """Paramètres du manteau d'une variante : facteur de fonte des trois classes multiplié, seuil de fonte décalé (degrés)."""
    out = dict(p_snow)
    for cover in DegreJourModifie.CLASSES:
        out[f"coeff_fonte_{cover}"] = p_snow[f"coeff_fonte_{cover}"] * float(multiplier)
        out[f"seuil_fonte_{cover}"] = p_snow[f"seuil_fonte_{cover}"] + float(offset)
    return out


def absolute_parameters(column, p_snow: dict, scale: float, threshold: float) -> dict:
    """Paramètres du manteau à échelle de fonte et seuil de fonte uniformes : facteur de fonte de chaque classe de couvert de la colonne (m par degré et par jour) multiplié par `scale`, seuil de fonte `threshold` (degrés) sur tous les tronçons."""
    if getattr(column, "_melt_anchored", False):
        raise NotImplementedError("sonde du calendrier de fonte : mode absolu sans objet quand les taux de fonte sont ancrés par territoire")
    out = dict(p_snow)
    like = p_snow["coeff_fonte_conifers"]
    for cover, raw in (("conifers", column.sp_fonte_conif), ("feuillus", column.sp_fonte_feu), ("decouver", column.sp_fonte_dec)):
        out[f"coeff_fonte_{cover}"] = torch.ones_like(like) * torch.nn.functional.softplus(raw).detach().to(like.dtype) / 1000.0 * float(scale)
        out[f"seuil_fonte_{cover}"] = torch.full_like(like, float(threshold))
    return out


def load_reference(territories, dates, folder: str) -> np.ndarray:
    """Manteau de référence (jours, tronçons) aligné sur `dates`, lu dans `<folder>/neisim-<territoire>.npz` (valeurs, node_idx, n_nodes, times) ; NaN hors de la couverture."""
    dates = pd.DatetimeIndex(dates)
    parts = []
    for name, n_nodes in territories:
        f = np.load(f"{folder}/neisim-{str(name).lower()}.npz", allow_pickle=True)
        if int(f["n_nodes"]) != int(n_nodes):
            raise ValueError(f"neisim-{name} : {int(f['n_nodes'])} tronçons, le domaine en compte {n_nodes}")
        times = pd.DatetimeIndex(f["times"])
        out = np.full((len(dates), int(n_nodes)), np.nan, dtype=np.float32)
        rows = times.get_indexer(dates)
        found = rows >= 0
        out[np.ix_(np.flatnonzero(found), f["node_idx"])] = f["valeurs"][rows[found]]
        parts.append(out)
    return np.concatenate(parts, axis=1)


def calendar_errors(swe: torch.Tensor, reference_days: dict, windows: dict, fractions, min_peak_mm: float):
    """Écart du calendrier simulé à la référence, hiver par hiver : (hivers, fractions, tronçons), en jours, négatif quand le manteau simulé fond plus tôt."""
    return torch.stack([depletion_days(swe[a:b], fractions, min_peak_mm)[1] - reference_days[year] for year, (a, b) in windows.items()])


def prepare_ground_sites(table: pd.DataFrame, dates, min_reference_mm: float = 30.0) -> pd.DataFrame:
    """Relevés de neige au sol prêts pour `ground_calendar_errors`.

    `table` porte, par relevé, le site (`site`), le tronçon le plus proche dans l'ordre du domaine (`node`), la date (`date`) et l'équivalent en eau mesuré en mm (`swe_mm`). Pour chaque site et chaque hiver (année de la fonte), le relevé de référence est le premier de mars dont la valeur atteint `min_reference_mm` ; les relevés suivants, jusqu'au 31 mai, portent la part mesurée du manteau de référence encore présente. Rend une ligne par relevé suivant : site, winter, node, day (indice dans `dates`), reference_day, observed_share.
    """
    dates = pd.DatetimeIndex(dates)
    t = table.copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    t["day"] = dates.get_indexer(t["date"])
    t = t[(t["day"] >= 0) & t["date"].dt.month.between(3, 5) & np.isfinite(t["swe_mm"])].copy()
    t["winter"] = t["date"].dt.year
    rows = []
    for (site, winter), g in t.sort_values("date").groupby(["site", "winter"]):
        march = g[(g["date"].dt.month == 3) & (g["swe_mm"] >= min_reference_mm)]
        if march.empty:
            continue
        ref = march.iloc[0]
        later = g[g["date"] > ref["date"]]
        for _, r in later.iterrows():
            rows.append((site, int(winter), int(ref["node"]), int(r["day"]), int(ref["day"]), float(r["swe_mm"]) / float(ref["swe_mm"])))
    return pd.DataFrame(rows, columns=["site", "winter", "node", "day", "reference_day", "observed_share"])


def ground_calendar_errors(swe: torch.Tensor, prepared: pd.DataFrame, winters) -> pd.DataFrame:
    """Écart du calendrier simulé au calendrier mesuré au sol, par site, sur les hivers demandés.

    Pour chaque relevé suivant le relevé de référence : part simulée du manteau de référence encore présente au même jour, au tronçon du site, moins la part mesurée. Sans dimension ; négatif quand le manteau simulé fond plus tôt que celui du site. C'est un calendrier, pas une quantité : chaque côté est rapporté à son propre manteau de référence. Rend, par site : bias (moyenne des écarts), cost (moyenne des écarts absolus), n (nombre de relevés).
    """
    sub = prepared[prepared["winter"].isin(list(winters))]
    if sub.empty:
        return pd.DataFrame(columns=["site", "bias", "cost", "n"])
    node = torch.as_tensor(sub["node"].to_numpy().copy(), dtype=torch.long)
    at = swe[torch.as_tensor(sub["day"].to_numpy().copy(), dtype=torch.long), node]
    ref = swe[torch.as_tensor(sub["reference_day"].to_numpy().copy(), dtype=torch.long), node]
    share = torch.where(ref > 0, at / ref.clamp(min=1e-6), torch.full_like(at, float("nan"))).numpy()
    err = pd.DataFrame({"site": sub["site"].to_numpy(), "e": share - sub["observed_share"].to_numpy()}).dropna()
    return err.groupby("site")["e"].agg(bias="mean", cost=lambda e: float(np.mean(np.abs(e))), n="size").reset_index()


def run_snow_calendar(model, forcing, day_of_year, dates, node_coords, territorial, reference: np.ndarray, spec_path: str, station_idx=None, territories=None) -> None:
    with open(spec_path, "rb") as f:
        spec = tomllib.load(f)
    fractions = [float(x) for x in spec.get("fractions", (0.75, 0.5, 0.1))]
    min_peak = float(spec.get("min_peak_mm", 30.0))
    absolute = bool(spec.get("absolute", False))
    relief = None
    if spec.get("bands"):
        from meandre.run.imposed_fields import read_imposed_fields
        table = read_imposed_fields(spec["bands"], territories)
        names = sorted((c for c in table if c.startswith("dz_")), key=lambda c: int(c[3:]))
        relief = torch.from_numpy(np.nan_to_num(np.stack([table[c] for c in names]), nan=0.0))
        lapse = float(spec["lapse_c_per_km"])
        print(f"[calendrier de fonte] {len(names)} tranches d'altitude par tronçon, gradient {lapse:g} degrés par kilomètre ; tranche haute moins tranche basse, médiane {float((relief[-1] - relief[0]).median()):.0f} m", flush=True)
    windows_fit = winter_windows(dates, *spec["fit_winters"])
    windows_check = winter_windows(dates, *spec["check_winters"])
    column = model.vertical_column
    with torch.no_grad():
        spatial = model.spatial_encoder(node_coords, territorial.to_tensor())
        column._node_lat = node_coords[:, 1]
        column.params_from_nerf(spatial, territorial, node_coords)
        base = column._static["snow"]
        ref = torch.from_numpy(reference)
        ref_days = {year: depletion_days(ref[a:b], fractions, min_peak)[1] for year, (a, b) in {**windows_fit, **windows_check}.items()}
        variants = [(float(m), float(o)) for m in spec["multipliers"] for o in spec["offsets"]]
        bias_fit, cost_fit, bias_check, cost_check, neutral = [], [], [], [], None
        ground = prepare_ground_sites(pd.read_parquet(spec["ground_sites"]), dates) if spec.get("ground_sites") else None
        ground_sites = np.array(sorted(ground["site"].unique())) if ground is not None else None
        ground_out = {"bias_fit": [], "cost_fit": [], "bias_check": [], "cost_check": [], "n_fit": None}
        for multiplier, offset in variants:
            t0 = time.perf_counter()
            parameters = absolute_parameters(column, base, multiplier, offset) if absolute else variant_parameters(base, multiplier, offset)
            swe = snow_only(column, forcing, day_of_year, parameters) if relief is None else banded_snow(column, forcing, day_of_year, parameters, relief, lapse)
            e_fit = calendar_errors(swe, ref_days, windows_fit, fractions, min_peak)
            e_check = calendar_errors(swe, ref_days, windows_check, fractions, min_peak)
            if ground is not None:
                for part, wins in (("fit", windows_fit), ("check", windows_check)):
                    g = ground_calendar_errors(swe, ground, wins.keys()).set_index("site").reindex(ground_sites)
                    ground_out[f"bias_{part}"].append(g["bias"].to_numpy(dtype=float))
                    ground_out[f"cost_{part}"].append(g["cost"].to_numpy(dtype=float))
                    if part == "fit":
                        ground_out["n_fit"] = g["n"].fillna(0).to_numpy(dtype=float)
            bias_fit.append(torch.nanmean(e_fit, dim=0))
            cost_fit.append(torch.nanmean(e_fit.abs().flatten(0, 1), dim=0))
            bias_check.append(torch.nanmean(e_check, dim=0))
            cost_check.append(torch.nanmean(e_check.abs().flatten(0, 1), dim=0))
            if not absolute and multiplier == 1.0 and offset == 0.0 and station_idx is not None:
                neutral = swe[:, torch.as_tensor(station_idx, dtype=torch.long).cpu()].numpy()
            print(f"[calendrier de fonte] {'échelle' if absolute else 'facteur x'} {multiplier:g}, seuil {offset:+g} degré : écart médian des tronçons, hivers du calage, " + ", ".join(f"{int(round(100 * fr))} % {float(torch.nanmedian(bias_fit[-1][i])):+.1f} j" for i, fr in enumerate(fractions)) + f" | écart absolu moyen {float(torch.nanmedian(cost_fit[-1])):.1f} j | {time.perf_counter() - t0:.0f} s", flush=True)
        cost = torch.stack(cost_fit)
        best = torch.where(torch.isfinite(cost), cost, torch.full_like(cost, float("inf"))).argmin(0)
        usable = torch.isfinite(cost).any(0)
        check = torch.stack(cost_check)
        chosen = check.gather(0, best[None, :])[0]
        neutral_index = variants.index((1.0, 0.0)) if (1.0, 0.0) in variants and not absolute else None
        line = f"[calendrier de fonte] {int(usable.sum())} tronçons calés sur {len(windows_fit)} hivers ; hivers de vérification ({len(windows_check)}) : écart absolu moyen médian {float(torch.nanmedian(chosen[usable])):.1f} j avec la variante choisie par tronçon"
        if neutral_index is not None:
            line += f", {float(torch.nanmedian(check[neutral_index][usable])):.1f} j sans calage"
        print(line, flush=True)
    np.savez_compressed(spec["output"], multipliers=np.array([v[0] for v in variants]), offsets=np.array([v[1] for v in variants]), fractions=np.array(fractions), bias_fit=torch.stack(bias_fit).numpy(), cost_fit=cost.numpy(), bias_check=torch.stack(bias_check).numpy(), cost_check=check.numpy(), best=best.numpy(), usable=usable.numpy(), absolute=np.array(absolute), dates=np.array([str(d)[:10] for d in pd.DatetimeIndex(dates)]), **({"swe_stations_neutral": neutral} if neutral is not None else {}), **({"ground_sites": ground_sites, "ground_nodes": ground.groupby("site")["node"].first().reindex(ground_sites).to_numpy(), "ground_n_fit": ground_out["n_fit"], **{f"ground_{k}": np.stack(v) for k, v in ground_out.items() if k != "n_fit"}} if ground is not None else {}))
    print(f"[calendrier de fonte] écrit : {spec['output']}", flush=True)
