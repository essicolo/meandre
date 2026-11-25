"""Années de sélection prises dans la période d'entraînement (`trainer.selection_years`).

Motif (2026-11-24). La validation 2019-2021 est la période la plus sèche en été des trois découpages possibles, et la période jugée 2022-2024 la plus humide : le point de reprise retenu l'est sur un régime qui n'est pas celui qu'on juge. Les étés humides 2008 et 2011, pris dans la période d'entraînement, entrent alors dans la perte de sélection de chaque époque, à côté de la validation.

Chaque année est simulée sans gradient, avec les poids de fin d'époque, depuis l'état du modèle au début du bloc d'entraînement qui contient son premier janvier ; seuls les jours de l'année sont gardés. L'état de départ vient des poids d'avant les pas de l'époque, comme celui de la validation, qui part de l'état de fin d'entraînement.

Deux usages, au choix de `trainer.selection_years_in_gradient` : les années restent dans la perte d'entraînement, ou leurs débits observés en sont retirés et ne servent qu'à la sélection.
"""
from __future__ import annotations

import datetime as dt

import torch
from torch import Tensor


def selection_windows(years: str, date_start: str, train_slice: slice) -> list[tuple[int, int, int]]:
    """(année, premier jour, lendemain du dernier) en indices du forçage, pour chaque année listée (séparées par des virgules)."""
    origin = dt.date.fromisoformat(date_start)
    out = []
    for y in [int(x) for x in years.replace(" ", "").split(",") if x]:
        a = (dt.date(y, 1, 1) - origin).days
        b = (dt.date(y + 1, 1, 1) - origin).days
        if a < train_slice.start or b > train_slice.stop:
            raise ValueError(f"année de sélection {y} hors de la période d'entraînement (jours {train_slice.start} à {train_slice.stop} du forçage)")
        out.append((y, a, b))
    return out


def masked_observations(q_obs: Tensor, windows: list[tuple[int, int, int]], train_start: int) -> Tensor:
    """Copie des débits observés sans les jours des années de sélection (NaN), l'original intact."""
    q = q_obs.clone()
    for _, a, b in windows:
        q[a - train_start:b - train_start] = float("nan")
    return q


def _detached(v):
    if isinstance(v, Tensor):
        return v.detach()
    if hasattr(v, "detach") and callable(v.detach) and not isinstance(v, torch.nn.Module):
        return v.detach()
    if isinstance(v, dict):
        return {k: _detached(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_detached(x) for x in v]
    return v


def capture(model, state, block_start: int, continue_state: bool) -> dict:
    """Photographie, au début d'un bloc, de quoi rejouer la simulation depuis ce jour : état, état interne des modules, sans graphe."""
    photo = [(m, {k: _detached(v) for k, v in d.items()}) for m, d in model._snapshot_attributes()]
    return {"state": state.detach(), "attributes": photo, "block_start": block_start, "continue_state": continue_state}


def replay(model, photo: dict, data, start: int, stop: int, tbptt_steps: int = 0) -> Tensor:
    """Débit simulé aux stations, sans gradient, des jours start à stop - 1, depuis la photographie ; l'état interne du modèle est rendu tel qu'il était."""
    current = model._snapshot_attributes()
    model._restore_attributes(photo["attributes"])
    try:
        sl = slice(photo["block_start"], stop)
        with torch.no_grad():
            q, _ = model.simulate(forcing=data.forcing[sl], initial_state=photo["state"], graph=data.graph, node_coords=data.node_coords, territorial=data.territorial, withdrawals=data.withdrawals.slice(sl.start, sl.stop), day_of_year=data.day_of_year[sl], tbptt_steps=tbptt_steps, continue_state=photo["continue_state"])
    finally:
        model._restore_attributes(current)
    return q[start - photo["block_start"]:, data.station_mask].detach()
