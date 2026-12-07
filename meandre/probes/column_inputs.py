"""Sonde des entrées de la colonne : neige et ETP seules, une fois, pour tous les tronçons et tous les jours (2026-12-07).

Motif : toute épreuve sur la colonne (lois apprises, sol à tranches) refaisait, dans une passe complète du pilote d'une à deux heures, la neige et l'ETP, qui ne dépendent pas du sol. Cette sonde les calcule seules, avec les paramètres du modèle chargé, et les écrit dans un fichier que les bancs de colonne lisent ensuite en quelques secondes.

Contenu du fichier (npz) :
- par tronçon et par jour : `apport` (pluie et fonte arrivant au sol, mm/j), `etp` (Penman-Monteith de référence, multipliée par le facteur du couvert nival quand column.penman_snow est posé, SANS le coefficient cultural K_c, mm/j), `tmean` (°C), `swe` (mm) ;
- par tronçon : attributs du territoire normalisés (`attributes`), aire locale (`area_km2`), coordonnées, arêtes du réseau (`edge_index`) ;
- par station : indice du tronçon (`station_idx`), identifiant, débit observé (`q_obs`, m3/s), et matrice des poids de bassin (`basin_weights`, stations × tronçons, aire locale des tronçons en amont rapportée à l'aire du bassin) ;
- `dates`.

Limite assumée : l'interception par le couvert n'est pas retirée (la pluie captée puis évaporée par le feuillage arrive ici au sol) ; l'écart à l'apport d'une passe complète se lit en comparant à son export aux stations (ETL_DUMP_STATIONS, `basin_snowmelt`).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from meandre.hydrotel.snow import DegreJourModifie, init_state as snow_init_state
from meandre.utils import settings


def basin_weights(edge_index, station_idx, area):
    """Poids (stations × tronçons) : aire locale de chaque tronçon en amont de la station (station comprise), rapportée à l'aire du bassin."""
    src, dst = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
    parents = {}
    for a, b in zip(src, dst):
        parents.setdefault(int(b), []).append(int(a))
    W = np.zeros((len(station_idx), len(area)), dtype=np.float32)
    for k, n0 in enumerate(np.asarray(station_idx).tolist()):
        seen, stack = {int(n0)}, [int(n0)]
        while stack:
            for p in parents.get(stack.pop(), []):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        ix = np.fromiter(seen, int)
        W[k, ix] = area[ix] / area[ix].sum()
    return W


def run_column_inputs(model, forcing, day_of_year, dates, node_coords, territorial, graph, station_idx, station_ids, q_obs, output):
    column = model.vertical_column
    t0 = time.perf_counter()
    n_days, n_nodes = forcing.shape[0], forcing.shape[1]
    with torch.no_grad():
        spatial = model.spatial_encoder(node_coords, territorial.to_tensor())
        column._node_lat = node_coords[:, 1]
        column.params_from_nerf(spatial, territorial, node_coords)
        ps = column._static["snow"]
        state = snow_init_state(n_nodes, device=forcing.device, dtype=forcing.dtype)
        apport = torch.empty((n_days, n_nodes), dtype=torch.float32)
        etp = torch.empty((n_days, n_nodes), dtype=torch.float32)
        swe = torch.empty((n_days, n_nodes), dtype=torch.float32)
        sw_channel = getattr(column, "sw_channel", None)
        penman_snow = bool(settings.get("column.penman_snow"))
        for t in range(n_days):
            day = forcing[t]
            P, tmin, tmax, Rn, u2, ea = (day[:, i] for i in range(6))
            rain, snowfall = column._split_precip(P, tmin, tmax, ea=ea)
            doy = day_of_year[t]
            doy = doy.to(P.dtype) if torch.is_tensor(doy) else torch.tensor(float(doy), dtype=P.dtype, device=P.device)
            water, state = column.snow(tmin, tmax, rain, snowfall, doy, state, ps, sw_in=(day[:, sw_channel] if sw_channel is not None else None))
            demand = column._etp(tmin, tmax, Rn, u2, ea)
            if penman_snow:
                # Même facteur que HydrotelColumn.forward : demande rapportée au rayonnement absorbé sous le manteau.
                cover = state["couvert_nival_mm"]
                albedo = sum(ps[f"pct_{c}" if c != "decouver" else "pct_autres"] * state[f"albedo_{c}"] for c in DegreJourModifie.CLASSES)
                f = 1.0 - torch.exp(-torch.clamp(cover, min=0.0) / float(settings.get("column.penman_snow_swe_scale_mm")))
                demand = demand * (1.0 - f + f * torch.clamp(1.0 - albedo, min=0.0) / (1.0 - float(settings.get("column.penman_forcing_albedo"))))
            apport[t] = water.float().cpu()
            etp[t] = demand.float().cpu()
            swe[t] = state["couvert_nival_mm"].float().cpu()
    tmean = (0.5 * (forcing[..., 1] + forcing[..., 2])).float().cpu()
    area = territorial.get_physical("area_km2_local").float().cpu().numpy()
    station_idx = np.asarray(torch.as_tensor(station_idx).cpu())
    W = basin_weights(graph.edge_index, station_idx, area)
    # Les débits observés du pilote commencent au début de l'entraînement (td.q_obs = q_obs[train_slice.start:]) et finissent avec le forçage : ils sont alignés ici sur les dates du forçage, NaN avant.
    q = torch.as_tensor(q_obs).float().cpu().numpy()
    q_full = np.full((n_days, q.shape[1]), np.nan, dtype=np.float32)
    q_full[n_days - q.shape[0]:] = q
    np.savez(output, apport=apport.numpy(), etp=etp.numpy(), tmean=tmean.numpy(), swe=swe.numpy(), attributes=territorial.to_tensor().float().cpu().numpy(), area_km2=area, node_coords=node_coords.float().cpu().numpy(), edge_index=graph.edge_index.cpu().numpy(), station_idx=station_idx, station_ids=np.array(station_ids, dtype=object), q_obs=q_full, basin_weights=W, dates=np.array([str(d)[:10] for d in pd.DatetimeIndex(dates)]))
    print(f"[entrees de la colonne] {n_nodes} tronçons, {n_days} jours, {len(station_idx)} stations ; apport moyen {float(apport.mean()) * 365.25:.0f} mm/an, ETP moyenne {float(etp.mean()) * 365.25:.0f} mm/an ; {time.perf_counter() - t0:.0f} s ; écrit : {output}", flush=True)
